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
Pure pack/parse functions first, then ArduinoLink (port handling).
"""

from __future__ import annotations

import contextlib
import math
import re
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
    LEDS = "LEDS"
    ENABLE = "ENABLE"
    HOLD = "HOLD"
    SERVO = "SERVO"
    STOP = "STOP"


LED_COLORS = ("OFF", "R", "G", "B")
SERVO_NAMES = ("SWING", "GRIP", "BUNCH")
SERVO_MAX_DEG = 180
SERVO_REST_DEG = {"SWING": 0, "GRIP": 10, "BUNCH": 0}  # where ENABLE powers them up
SERVO_MAX_MS_PER_DEG = 99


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
    ALREADY_ON = "ALREADY_ON"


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


def pack_leds(seq: int, top: str, bottom: str) -> bytes:
    """Top LED shows the height verdict, bottom LED the colour verdict."""
    _check_seq(seq)
    for color in (top, bottom):
        if color not in LED_COLORS:
            raise ValueError(f"LED colour must be one of {LED_COLORS}, got {color!r}")
    return _line(Command.LEDS, seq, top, bottom)


def pack_enable(seq: int, on: bool) -> bytes:
    _check_seq(seq)
    return _line(Command.ENABLE, seq, 1 if on else 0)


def _check_servo(name: str, angle: int, ms_per_deg: int) -> None:
    if name not in SERVO_NAMES:
        raise ValueError(f"servo must be one of {SERVO_NAMES}, got {name!r}")
    if isinstance(angle, bool) or not isinstance(angle, int) or not 0 <= angle <= SERVO_MAX_DEG:
        raise ValueError(f"{name} angle must be a whole number 0..{SERVO_MAX_DEG}: {angle!r}")
    if (
        isinstance(ms_per_deg, bool)
        or not isinstance(ms_per_deg, int)
        or not 0 <= ms_per_deg <= SERVO_MAX_MS_PER_DEG
    ):
        raise ValueError(f"ms_per_deg must be 0..{SERVO_MAX_MS_PER_DEG}, got {ms_per_deg!r}")


def pack_servo(seq: int, name: str, angle: int, ms_per_deg: int) -> bytes:
    """Move one servo to `angle` degrees, one degree every `ms_per_deg` ms (0 = jump)."""
    _check_seq(seq)
    _check_servo(name, angle, ms_per_deg)
    return _line(Command.SERVO, seq, name, angle, ms_per_deg)


def pack_hold(seq: int, name: str, angle: int) -> bytes:
    """Power one limp servo holding `angle`: it stays put if that is where it sits."""
    _check_seq(seq)
    _check_servo(name, angle, 0)
    return _line(Command.HOLD, seq, name, angle)


def pack_stop(seq: int) -> bytes:
    _check_seq(seq)
    return _line(Command.STOP, seq)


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
    expected = {
        Command.STATUS: 3,
        Command.ENABLE: 3,
        Command.LEDS: 4,
        Command.HOLD: 4,
        Command.SERVO: 5,
        Command.RESULT: 6,
    }.get(cmd, 2)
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
    if cmd is Command.LEDS and not all(a in LED_COLORS for a in args):
        raise ProtocolError(f"bad LED colours {args!r}")
    if cmd is Command.ENABLE and args[0] not in ("0", "1"):
        raise ProtocolError(f"bad enable flag {args[0]!r}")
    if cmd is Command.HOLD:
        try:
            if not args[1].isdigit():
                raise ValueError("angle must be digits")
            _check_servo(args[0], int(args[1]), 0)
        except ValueError as exc:
            raise ProtocolError(str(exc)) from exc
    if cmd is Command.SERVO:
        try:
            if not (args[1].isdigit() and args[2].isdigit()):
                raise ValueError("angle and rate must be digits")
            _check_servo(args[0], int(args[1]), int(args[2]))
        except ValueError as exc:
            raise ProtocolError(str(exc)) from exc
    return ParsedCommand(cmd, seq, args)


# Field grammar shared with the firmware (protocol.cpp); stricter than float():
#   height = "NA" | 1*3DIGIT [ "." DIGIT ]      conf = ("0" | "1") [ "." 1*2DIGIT ], <= 1
HEIGHT_RE = re.compile(r"NA|\d{1,3}(\.\d)?")
CONF_RE = re.compile(r"[01](\.\d{1,2})?")


def valid_height_token(token: str) -> bool:
    return HEIGHT_RE.fullmatch(token) is not None


def valid_conf_token(token: str) -> bool:
    return CONF_RE.fullmatch(token) is not None and float(token) <= 1.0


def _validate_result_fields(height: str, color: str, decision: str, conf: str) -> None:
    if not valid_height_token(height):
        raise ProtocolError(f"bad height {height!r}")
    if color not in set(ColorClass):
        raise ProtocolError(f"bad color {color!r}")
    if decision not in set(Decision):
        raise ProtocolError(f"bad decision {decision!r}")
    if not valid_conf_token(conf):
        raise ProtocolError(f"bad confidence {conf!r}")


# ================================================================ port handling

SIMULATED_PORT = "SIMULATED"
_ARDUINO_VIDS = {0x2341, 0x2A03, 0x1A86}  # Arduino LLC/SRL, and CH340 clones


class LinkError(RuntimeError):
    """The Arduino did not answer as expected (wrong port, sketch, baud, timeout)."""


class LinkDisconnected(LinkError):
    """The serial port went away (USB unplugged, board reset by another app...)."""


@dataclass(frozen=True)
class PortInfo:
    device: str
    description: str
    likely_arduino: bool


def list_ports(include_simulated: bool = True) -> list[PortInfo]:
    """Serial ports, likely Arduinos first. On macOS use the /dev/cu.* devices."""
    from serial.tools import list_ports as lp

    ports = []
    for p in lp.comports():
        likely = (p.vid in _ARDUINO_VIDS) or "usbmodem" in p.device or "usbserial" in p.device
        ports.append(PortInfo(p.device, p.description or "", likely))
    ports.sort(key=lambda p: (not p.likely_arduino, p.device))
    if include_simulated:
        ports.append(PortInfo(SIMULATED_PORT, "SIMULATED Arduino (no hardware)", False))
    return ports


def _open_serial(port: str, baud: int):
    if port == SIMULATED_PORT:
        from me320_sensing.arduino_sim import SimulatedSerial

        return SimulatedSerial(actuators_enabled=True)  # like the real firmware build
    import serial

    return serial.Serial(port, baud, timeout=0.05, write_timeout=1.0)


class ArduinoLink:
    """Thread-safe request/ACK client for the Uno firmware.

    Opening the port resets an Uno (DTR), so open() waits for its boot READY and
    then performs a HELLO handshake. Each request gets a new sequence number and is
    retransmitted once on timeout; the firmware answers a repeat with ACK,<seq>,DUP
    and does not apply it twice.
    """

    def __init__(self, settings, log=None, opener=_open_serial) -> None:
        import threading

        self.settings = settings
        self._log = log or (lambda _msg: None)
        self._opener = opener
        self._lock = threading.Lock()
        self._ser = None
        self._handshaken = False
        self.port: str | None = None
        self.seq = 0
        # Last angle the firmware reported for each servo; None = limp.
        self.servo_angles: dict[str, int | None] = dict.fromkeys(SERVO_NAMES)
        self.lcd: tuple[str, str] | None = None  # last display text echoed by firmware
        self.last_tx = ""
        self.last_rx = ""

    @property
    def connected(self) -> bool:
        """True once the port is open AND the HELLO handshake has completed."""
        return self._ser is not None and self._handshaken

    @property
    def simulated(self) -> bool:
        return self.port == SIMULATED_PORT

    def open(self, port: str) -> None:
        import time

        self.close()
        try:
            ser = self._opener(port, self.settings.baud)
        except Exception as exc:
            raise LinkError(
                f"Could not open {port}: {exc}. Is another app (Arduino IDE Serial "
                "Monitor, another sensing window) using it?"
            ) from exc
        try:
            # One lock for the whole handshake: a request from another thread must not
            # be sent before HELLO, which resets the session (and disables the servos).
            with self._lock:
                self._ser, self.port, self.seq = ser, port, 0
                self.servo_angles = dict.fromkeys(SERVO_NAMES)  # HELLO disables the servos
                self._handshaken = False
                # The Uno reboots when the port opens: wait for its spontaneous READY.
                booted = self._wait(
                    lambda r: r.kind is ReplyKind.READY, self.settings.ready_timeout_s, locked=True
                )
                if booted:
                    self._log(f"Arduino booted on {port}")
                time.sleep(0.05)
                self._write(pack_hello())
                reply = self._wait(lambda r: r.kind is ReplyKind.READY, 2.0, locked=True)
            if reply is None:
                raise LinkError(
                    f"No READY from {port}: wrong port, sketch not flashed, or baud "
                    f"mismatch (expected {self.settings.baud})."
                )
            if reply.detail != str(PROTOCOL_VERSION):
                raise LinkError(f"Firmware protocol {reply.detail}, laptop {PROTOCOL_VERSION}")
            self._handshaken = True
        except Exception:
            self.close()
            self.port = None  # never connected: "not connected", not "lost"
            raise

    def close(self) -> None:
        with self._lock:
            if self._ser is not None:
                with contextlib.suppress(Exception):  # closing a dead port must not raise
                    self._ser.close()
            self._ser = None

    # -- low level (call with the lock held) ---------------------------------
    def _write(self, packet: bytes) -> None:
        try:
            self._ser.write(packet)
        except Exception as exc:
            self._disconnected(exc)
        self.last_tx = packet.decode("ascii").strip()

    def _readline(self) -> Reply | None:
        try:
            raw = self._ser.readline()
        except Exception as exc:
            self._disconnected(exc)
        if not raw:
            return None
        try:
            reply = parse_reply(raw)
        except ProtocolError as exc:
            self._log(f"ignored malformed line from Arduino: {raw!r} ({exc})")
            return None
        if reply.kind is ReplyKind.INFO:
            if reply.detail.startswith("lcd:") and "|" in reply.detail:
                l1, l2 = reply.detail[4:].split("|", 1)
                self.lcd = (l1, l2)
            self._log(f"Arduino: {reply.detail}")
        else:
            self.last_rx = raw.decode("ascii", "replace").strip()
        return reply

    def _wait(self, match, timeout_s: float, locked: bool = False) -> Reply | None:
        import time

        def loop():
            end = time.monotonic() + timeout_s
            while time.monotonic() < end:
                reply = self._readline()
                if reply is not None and match(reply):
                    return reply
            return None

        if locked:
            return loop()
        with self._lock:
            return loop()

    def _disconnected(self, exc: Exception):
        ser, self._ser = self._ser, None
        if ser is not None:
            with contextlib.suppress(Exception):
                ser.close()
        raise LinkDisconnected(f"Serial connection lost: {exc}") from exc

    # -- requests ------------------------------------------------------------
    def request(self, build) -> Reply:
        """Send build(seq); return the matching ACK or ERROR reply."""
        with self._lock:
            return self._request_locked(build)

    def _request_locked(self, build) -> Reply:
        if self._ser is None:
            raise LinkError("Arduino not connected")
        seq = next_seq(self.seq)
        self.seq = seq
        packet = build(seq)
        for attempt in (1, 2):
            self._write(packet)
            reply = self._wait(
                lambda r: r.kind in (ReplyKind.ACK, ReplyKind.ERROR) and r.seq in (seq, 0),
                self.settings.ack_timeout_s,
                locked=True,
            )
            if reply is not None:
                return reply
            if attempt == 1:
                self._log(f"no reply to seq {seq}, retransmitting")
        raise LinkError(f"No ACK for seq {seq} after retransmit")

    # -- LEDs and servos -----------------------------------------------------
    def set_leds(self, top: str, bottom: str) -> Reply:
        return self.request(lambda s: pack_leds(s, top, bottom))

    def enable_actuators(self, on: bool) -> Reply:
        """Power the limp servos at rest (swing 0, gripper open; a servo that is already
        held stays where it is), or let every servo go limp."""
        reply = self.request(lambda s: pack_enable(s, on))
        if reply.kind is ReplyKind.ERROR:
            raise LinkError(f"Arduino refused ENABLE: {reply.detail}")
        self.servo_angles = {
            name: (SERVO_REST_DEG[name] if angle is None else angle) if on else None
            for name, angle in self.servo_angles.items()
        }
        return reply

    def hold_servo(self, name: str, angle: int) -> Reply:
        """Power one limp servo holding `angle`, leaving the others as they are.

        A servo cannot report its position: it stays put only if `angle` is where it
        already sits, otherwise it jumps there at full speed.
        """
        _check_servo(name, angle, 0)
        reply = self.request(lambda s: pack_hold(s, name, angle))
        if reply.kind is ReplyKind.ERROR:
            raise LinkError(f"Arduino refused HOLD {name} {angle}: {reply.detail}")
        self.servo_angles[name] = angle
        return reply

    def move_servo(
        self, name: str, angle: int, ms_per_deg: int, settle_timeout_s: float = 1.5
    ) -> Reply:
        """Move one servo and return once the firmware reports it has arrived.

        Raises LinkError if the move is refused, stopped, or does not finish in the
        time the motion should take plus `settle_timeout_s`.
        """
        _check_servo(name, angle, ms_per_deg)
        prefix = f"servo:{name},"
        with self._lock:
            reply = self._request_locked(lambda s: pack_servo(s, name, angle, ms_per_deg))
            if reply.kind is ReplyKind.ERROR:
                raise LinkError(f"Arduino refused SERVO {name} {angle}: {reply.detail}")
            done = self._wait(
                lambda r: (
                    r.kind is ReplyKind.INFO
                    and r.detail.startswith(prefix)
                    and r.detail.endswith((",DONE", ",STOPPED"))
                ),
                SERVO_MAX_DEG * ms_per_deg / 1000 + settle_timeout_s,
                locked=True,
            )
        # No report: the firmware keeps stepping to the target, so assume it gets there.
        self.servo_angles[name] = int(done.detail.split(",")[1]) if done else angle
        if done is None:
            raise LinkError(f"{name} move to {angle} did not finish (no DONE from the Arduino)")
        if done.detail.endswith(",STOPPED"):
            raise LinkError(
                f"{name} stopped at {done.detail.split(',')[1]} before reaching {angle}"
            )
        return done

    def stop(self) -> Reply | None:
        """Halt every servo where it is.

        If a move on another thread holds the link, the STOP is written straight
        away without waiting for its acknowledgement (returns None); that move then
        ends with a "stopped" error.
        """
        if self._lock.acquire(blocking=False):
            try:
                return self._request_locked(pack_stop)
            finally:
                self._lock.release()
        if self._ser is None:
            raise LinkError("Arduino not connected")
        self.seq = next_seq(self.seq)
        self._write(pack_stop(self.seq))
        return None

    def ping(self) -> Reply:
        return self.request(pack_ping)

    def display_test(self) -> Reply:
        return self.request(pack_display_test)

    def send_status(self, state: StatusState) -> Reply:
        return self.request(lambda s: pack_status(s, state))

    def send_result(self, height_mm, color: ColorClass, decision: Decision, conf: float) -> Reply:
        """A display report only: the firmware never actuates on RESULT."""
        return self.request(lambda s: pack_result(s, height_mm, color, decision, conf))

    def send_harvest(self, actuators_enabled: bool) -> Reply:
        """Explicit test command, separate from any classification. Refused here
        unless the operator enabled actuators; V1 firmware refuses it anyway."""
        if not actuators_enabled:
            raise LinkError("HARVEST not sent: actuators are disabled on the laptop")
        return self.request(pack_harvest)
