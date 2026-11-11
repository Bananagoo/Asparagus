"""Line-oriented ASCII protocol between the laptop and the Arduino Uno.

Full grammar: docs/SERIAL_PROTOCOL.md. Summary (one line, '\\n'-terminated, <= 63 chars):

  laptop -> Uno                          Uno -> laptop
  HELLO,<ver>                            READY,<ver>
  PING,<seq>                             ACK,<seq>,OK | ACK,<seq>,DUP
  DISPLAY_TEST,<seq>                     ERROR,<seq>,<CODE>   (seq 0 = unknown)
  STATUS,<seq>,<STATE>                   INFO,<free text>     (diagnostics only)
  RESULT,<seq>,<height|NA>,<COLOR>,<DECISION>,<conf>
  HARVEST,<seq>   (firmware V1 always answers ERROR,<seq>,ACTUATORS_DISABLED)

RESULT is a report for the LCD. It is never an actuator command.
This module holds pure pack/parse functions; port handling is added later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from me320_sensing.models import ColorClass, Decision

PROTOCOL_VERSION = 1
MAX_LINE_CHARS = 63  # excluding the '\n'; the Uno buffer is 64 bytes
MAX_SEQ = 999_999
MAX_HEIGHT_MM = 999.9


class ProtocolError(ValueError):
    """A line that does not follow the protocol."""


class Command(StrEnum):
    HELLO = "HELLO"
    PING = "PING"
    DISPLAY_TEST = "DISPLAY_TEST"
    STATUS = "STATUS"
    RESULT = "RESULT"
    HARVEST = "HARVEST"


class StatusState(StrEnum):
    IDLE = "IDLE"
    UNCALIBRATED = "UNCALIBRATED"
    CALIBRATED = "CALIBRATED"
    NO_CAMERA = "NO_CAMERA"
    BUSY = "BUSY"


class ReplyKind(StrEnum):
    READY = "READY"
    ACK = "ACK"
    ERROR = "ERROR"
    INFO = "INFO"


class ErrorCode(StrEnum):
    BAD_PACKET = "BAD_PACKET"
    BAD_FIELD = "BAD_FIELD"
    UNKNOWN_CMD = "UNKNOWN_CMD"
    TOO_LONG = "TOO_LONG"
    STALE = "STALE"
    BAD_VERSION = "BAD_VERSION"
    ACTUATORS_DISABLED = "ACTUATORS_DISABLED"


@dataclass(frozen=True)
class Reply:
    kind: ReplyKind
    seq: int = 0
    detail: str = ""  # ACK: OK/DUP, ERROR: code, READY: version, INFO: text


@dataclass(frozen=True)
class ParsedCommand:
    command: Command
    seq: int = 0
    fields: tuple[str, ...] = ()


def next_seq(seq: int) -> int:
    """Sequence numbers run 1..MAX_SEQ and wrap to 1 (0 is reserved)."""
    return 1 if seq >= MAX_SEQ else seq + 1


# ---------------------------------------------------------------- packing


def _check_seq(seq: int) -> None:
    if isinstance(seq, bool) or not isinstance(seq, int) or not 1 <= seq <= MAX_SEQ:
        raise ValueError(f"sequence number must be an int in 1..{MAX_SEQ}, got {seq!r}")


def _line(*fields: object) -> bytes:
    text = ",".join(str(f) for f in fields)
    if len(text) > MAX_LINE_CHARS:
        raise ValueError(f"packet too long ({len(text)} > {MAX_LINE_CHARS}): {text}")
    return (text + "\n").encode("ascii")


def pack_hello(version: int = PROTOCOL_VERSION) -> bytes:
    return _line(Command.HELLO, version)


def pack_ping(seq: int) -> bytes:
    _check_seq(seq)
    return _line(Command.PING, seq)


def pack_display_test(seq: int) -> bytes:
    _check_seq(seq)
    return _line(Command.DISPLAY_TEST, seq)


def pack_status(seq: int, state: StatusState) -> bytes:
    _check_seq(seq)
    return _line(Command.STATUS, seq, StatusState(state))


def pack_result(
    seq: int,
    height_mm: float | None,
    color: ColorClass,
    decision: Decision,
    confidence: float,
) -> bytes:
    """Height None (or non-finite) is sent as NA. Confidence is clamped to 0..1."""
    _check_seq(seq)
    if height_mm is None or not math.isfinite(height_mm):
        height = "NA"
    elif 0.0 <= height_mm <= MAX_HEIGHT_MM:
        height = f"{height_mm:.1f}"
    else:
        raise ValueError(f"height out of range: {height_mm}")
    conf = 0.0 if not math.isfinite(confidence) else min(max(confidence, 0.0), 1.0)
    return _line(Command.RESULT, seq, height, ColorClass(color), Decision(decision), f"{conf:.2f}")


def pack_harvest(seq: int) -> bytes:
    """Encoded for completeness; V1 firmware refuses it (ACTUATORS_DISABLED)."""
    _check_seq(seq)
    return _line(Command.HARVEST, seq)


# ---------------------------------------------------------------- parsing


def _decode(line: bytes | str) -> str:
    if isinstance(line, bytes):
        try:
            line = line.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ProtocolError("non-ASCII bytes") from exc
    text = line.rstrip("\r\n")
    if not text:
        raise ProtocolError("empty line")
    if len(text) > MAX_LINE_CHARS:
        raise ProtocolError("line too long")
    if any(not c.isprintable() for c in text):
        raise ProtocolError("control characters in line")
    return text


def _parse_seq(token: str, allow_zero: bool = False) -> int:
    if not token.isdigit() or len(token) > 6:
        raise ProtocolError(f"bad sequence number {token!r}")
    seq = int(token)
    if seq == 0 and not allow_zero:
        raise ProtocolError("sequence number 0 is reserved")
    return seq


def parse_reply(line: bytes | str) -> Reply:
    """Parse one line sent by the Uno. Raises ProtocolError if malformed."""
    text = _decode(line)
    head, _, rest = text.partition(",")
    if head == ReplyKind.INFO:
        return Reply(ReplyKind.INFO, 0, rest)
    fields = text.split(",")
    if head == ReplyKind.READY and len(fields) == 2 and fields[1].isdigit():
        return Reply(ReplyKind.READY, 0, fields[1])
    if head == ReplyKind.ACK and len(fields) == 3 and fields[2] in ("OK", "DUP"):
        return Reply(ReplyKind.ACK, _parse_seq(fields[1]), fields[2])
    if head == ReplyKind.ERROR and len(fields) == 3 and fields[2] in set(ErrorCode):
        return Reply(ReplyKind.ERROR, _parse_seq(fields[1], allow_zero=True), fields[2])
    raise ProtocolError(f"unrecognised reply: {text!r}")


def parse_command(line: bytes | str) -> ParsedCommand:
    """Parse a laptop->Uno line. Mirrors the firmware parser, for tests and
    the offline simulated Arduino."""
    text = _decode(line)
    fields = text.split(",")
    try:
        cmd = Command(fields[0])
    except ValueError as exc:
        raise ProtocolError(f"unknown command {fields[0]!r}") from exc
    expected = {Command.STATUS: 3, Command.RESULT: 6}.get(cmd, 2)
    if len(fields) != expected:
        raise ProtocolError(f"{cmd} expects {expected} fields, got {len(fields)}")
    if cmd is Command.HELLO:
        if not fields[1].isdigit():
            raise ProtocolError("bad version")
        return ParsedCommand(cmd, 0, (fields[1],))
    seq = _parse_seq(fields[1])
    args = tuple(fields[2:])
    if cmd is Command.STATUS and args[0] not in set(StatusState):
        raise ProtocolError(f"bad status {args[0]!r}")
    if cmd is Command.RESULT:
        _validate_result_fields(*args)
    return ParsedCommand(cmd, seq, args)


def _validate_result_fields(height: str, color: str, decision: str, conf: str) -> None:
    if height != "NA":
        try:
            h = float(height)
        except ValueError as exc:
            raise ProtocolError(f"bad height {height!r}") from exc
        if not (math.isfinite(h) and 0.0 <= h <= MAX_HEIGHT_MM):
            raise ProtocolError(f"height out of range {height!r}")
    if color not in set(ColorClass):
        raise ProtocolError(f"bad color {color!r}")
    if decision not in set(Decision):
        raise ProtocolError(f"bad decision {decision!r}")
    try:
        c = float(conf)
    except ValueError as exc:
        raise ProtocolError(f"bad confidence {conf!r}") from exc
    if not 0.0 <= c <= 1.0:
        raise ProtocolError(f"confidence out of range {conf!r}")
