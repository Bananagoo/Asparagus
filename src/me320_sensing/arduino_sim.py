"""SIMULATED Arduino: a Python mirror of arduino/me320_harvester/protocol.cpp.

Used for demo mode and tests when no Uno is attached. tests/test_firmware_host.py
compiles the real C++ core on the laptop and checks that both produce identical
output for the same input, so this mirror cannot silently drift from the firmware.
"""

from __future__ import annotations

import collections
import time

from me320_sensing.serial_link import (
    PROTOCOL_VERSION,
    StatusState,
    valid_conf_token,
    valid_height_token,
)

LINE_MAX = 64  # firmware buffer incl. terminator: 63 visible chars
LCD_COLS = 16
_COLOR_LCD = {"BLACK": "BLACK", "NON_BLACK": "NON-BLK", "UNKNOWN": "UNKNOWN"}
_DECISIONS = ("ELIGIBLE", "REJECT", "UNKNOWN")
_EXPECTED_FIELDS = {
    "PING": 2,
    "DISPLAY_TEST": 2,
    "HARVEST": 2,
    "STOP": 2,
    "STATUS": 3,
    "ENABLE": 3,
    "LEDS": 4,
    "HOLD": 4,
    "SERVO": 5,
    "RESULT": 6,
}
_LED_NAMES = ("OFF", "R", "G", "B")
_SERVO_NAMES = ("SWING", "GRIP", "BUNCH")
SERVO_REST_DEG = {"SWING": 0, "GRIP": 10, "BUNCH": 0}  # where the firmware powers the servos up


def _small(token: str, max_digits: int, maximum: int) -> int | None:
    """Same grammar as parse_small() in protocol.cpp."""
    if not (1 <= len(token) <= max_digits and token.isascii() and token.isdigit()):
        return None
    if token[0] == "0" and len(token) > 1:
        return None
    value = int(token)
    return value if value <= maximum else None


def _seq(token: str) -> int | None:
    if not (1 <= len(token) <= 6 and token.isascii() and token.isdigit()):
        return None
    value = int(token)
    return value or None


class SimulatedFirmware:
    """Same state machine and output lines as the Uno sketch (serial-only mode)."""

    def __init__(self, actuators_enabled: bool = False) -> None:
        self.actuators_enabled = actuators_enabled
        self.last_seq = 0
        self.lcd = ("", "")
        self.leds = ("OFF", "OFF")  # top, bottom
        self.servo: dict[str, int | None] = dict.fromkeys(_SERVO_NAMES)  # None = limp
        self.moves: list[tuple[str, int, int]] = []  # (servo, angle, ms_per_deg) accepted
        self._buf = ""
        self._overflow = False
        self._bad = False

    def boot_lines(self) -> list[str]:
        return [
            "INFO,lcd=none (SIMULATED)",
            "INFO,actuators=" + ("ENABLED" if self.actuators_enabled else "disabled"),
            *self._show("ME320 READY", "WAITING LAPTOP"),
            f"READY,{PROTOCOL_VERSION}",
        ]

    def _show(self, l1: str, l2: str) -> list[str]:
        self.lcd = (l1[:LCD_COLS], l2[:LCD_COLS])
        return [f"INFO,lcd:{self.lcd[0]}|{self.lcd[1]}"]

    def feed(self, data: bytes) -> list[str]:
        """Feed raw bytes; returns the output lines (without line endings)."""
        out: list[str] = []
        for b in data:
            c = chr(b)
            if c == "\r":
                continue
            if c == "\n":
                if self._overflow:
                    out.append("ERROR,0,TOO_LONG")
                elif self._bad:
                    out.append("ERROR,0,BAD_PACKET")
                else:
                    out += self.handle_line(self._buf)
                self._buf, self._overflow, self._bad = "", False, False
            elif b < 0x20 or b > 0x7E:
                self._bad = True
            elif len(self._buf) >= LINE_MAX - 1:
                self._overflow = True
            else:
                self._buf += c
        return out

    def handle_line(self, line: str) -> list[str]:
        if line == "":
            return []
        tokens = line.split(",")
        n = len(tokens)
        if n > 8:  # firmware stops splitting after 8 tokens; any count != expected fails
            n = 9
        cmd = tokens[0]
        if cmd == "HELLO":
            if n != 2 or not (1 <= len(tokens[1]) <= 3 and tokens[1].isdigit()):
                return ["ERROR,0,BAD_PACKET"]
            if tokens[1] != "1":
                return ["ERROR,0,BAD_VERSION"]
            self.last_seq = 0
            self._set_enabled(False)
            return [*self._show("LAPTOP LINKED", "WAITING RESULT"), f"READY,{PROTOCOL_VERSION}"]
        if cmd not in _EXPECTED_FIELDS:
            seq = _seq(tokens[1]) if n >= 2 else None
            return [f"ERROR,{seq or 0},UNKNOWN_CMD"]
        seq = _seq(tokens[1]) if n >= 2 else None
        if seq is None:
            return ["ERROR,0,BAD_PACKET"]
        if n != _EXPECTED_FIELDS[cmd]:
            return [f"ERROR,{seq},BAD_FIELD"]
        if cmd == "STATUS" and tokens[2] not in set(StatusState):
            return [f"ERROR,{seq},BAD_FIELD"]
        if cmd == "RESULT":
            height, color, decision, conf = tokens[2:6]
            if not (
                valid_height_token(height)
                and color in _COLOR_LCD
                and decision in _DECISIONS
                and valid_conf_token(conf)
            ):
                return [f"ERROR,{seq},BAD_FIELD"]
        if cmd == "LEDS" and not (tokens[2] in _LED_NAMES and tokens[3] in _LED_NAMES):
            return [f"ERROR,{seq},BAD_FIELD"]
        if cmd == "ENABLE" and _small(tokens[2], 1, 1) is None:
            return [f"ERROR,{seq},BAD_FIELD"]
        angle = rate = None
        if cmd == "HOLD":
            angle = _small(tokens[3], 3, 180)
            if tokens[2] not in _SERVO_NAMES or angle is None:
                return [f"ERROR,{seq},BAD_FIELD"]
        if cmd == "SERVO":
            angle, rate = _small(tokens[3], 3, 180), _small(tokens[4], 2, 99)
            if tokens[2] not in _SERVO_NAMES or angle is None or rate is None:
                return [f"ERROR,{seq},BAD_FIELD"]

        if seq == self.last_seq:
            return [f"ACK,{seq},DUP"]
        wrapped = self.last_seq > 900_000 and seq < 100_000
        if seq < self.last_seq and not wrapped:
            return [f"ERROR,{seq},STALE"]

        out: list[str] = []
        if cmd == "HARVEST":
            if not self.actuators_enabled:
                return [f"ERROR,{seq},ACTUATORS_DISABLED"]
            self.last_seq = seq  # placeholders do nothing, so still refused
            return [f"ERROR,{seq},ACTUATORS_DISABLED"]
        after: list[str] = []
        if cmd == "LEDS":
            self.leds = (tokens[2], tokens[3])
            out = [f"INFO,leds:{tokens[2]},{tokens[3]}"]
        elif cmd == "ENABLE":
            on = tokens[2] == "1"
            if on and not self.actuators_enabled:
                return [f"ERROR,{seq},ACTUATORS_DISABLED"]
            self._set_enabled(on)
            out = [f"INFO,actuators:{'ON' if on else 'OFF'}"]
        elif cmd == "HOLD":
            if not self.actuators_enabled:
                return [f"ERROR,{seq},ACTUATORS_DISABLED"]
            if self.servo[tokens[2]] is not None:
                return [f"ERROR,{seq},ALREADY_ON"]
            self.servo[tokens[2]] = angle
            out = [f"INFO,servo:{tokens[2]},{angle},HELD"]
        elif cmd == "SERVO":
            if not (self.actuators_enabled and self.servo[tokens[2]] is not None):
                return [f"ERROR,{seq},ACTUATORS_DISABLED"]
            self.servo[tokens[2]] = angle
            self.moves.append((tokens[2], angle, rate))
            out = [f"INFO,servo:{tokens[2]},{angle},MOVING"]
            after = [f"INFO,servo:{tokens[2]},{angle},DONE"]  # no real motor: done at once
        elif cmd == "STOP":
            out = ["INFO,servo:STOP"]
        elif cmd == "DISPLAY_TEST":
            out = self._show("ME320 LCD TEST", "0123456789ABCDEF")
        elif cmd == "STATUS":
            out = self._show("ME320 STATUS", tokens[2])
        elif cmd == "RESULT":
            h = "--.-" if tokens[2] == "NA" else tokens[2]
            out = self._show(f"H {h} {_COLOR_LCD[tokens[3]]}", f"{tokens[4]} c{tokens[5]}")
        self.last_seq = seq
        return [*out, f"ACK,{seq},OK", *after]

    @property
    def enabled(self) -> bool:
        """Every servo is powered (ENABLE,<seq>,1, or a HOLD for each)."""
        return all(angle is not None for angle in self.servo.values())

    def _set_enabled(self, on: bool) -> None:
        """ENABLE: power the limp servos at rest (a held one stays), or let all go limp."""
        for name, angle in self.servo.items():
            self.servo[name] = (SERVO_REST_DEG[name] if angle is None else angle) if on else None


class SimulatedSerial:
    """Minimal pyserial-like object backed by SimulatedFirmware (for ArduinoLink)."""

    def __init__(self, *_args, actuators_enabled: bool = False, **_kwargs) -> None:
        self.firmware = SimulatedFirmware(actuators_enabled)
        self._rx = collections.deque(line + "\r\n" for line in self.firmware.boot_lines())
        self.is_open = True
        self.timeout = 0.05

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise OSError("simulated port closed")
        self._rx.extend(line + "\r\n" for line in self.firmware.feed(data))
        return len(data)

    def readline(self) -> bytes:
        if self._rx:
            return self._rx.popleft().encode("ascii")
        time.sleep(self.timeout)  # behave like a real port timing out
        return b""

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def close(self) -> None:
        self.is_open = False
