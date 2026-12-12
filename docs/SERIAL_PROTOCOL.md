# ME-320 serial protocol (version 1)

Laptop (Python, `me320_sensing/serial_link.py`) ↔ Arduino Uno (`arduino/me320_harvester/`).
The firmware's parser is `protocol.cpp`; `me320_sensing/arduino_sim.py` mirrors it, and
`tests/test_firmware_host.py` compiles the real C++ on the laptop and checks that both
produce **byte-identical** output for a corpus of edge cases plus 3000 fuzzed lines.

> **A `RESULT` is a report for the display. It is never an actuator command.**
> `ELIGIBLE` is a classification. Harvesting would need a separate, explicit `HARVEST`
> command, which V1 firmware always refuses with `ACTUATORS_DISABLED`.

## Framing

- USB serial, **115200 baud**, 8N1, ASCII only.
- One message per line, terminated by `\n`. A preceding `\r` is ignored (CRLF is fine).
- At most **63 characters** per line (the Uno buffer is 64 bytes). Longer lines are
  discarded up to the next `\n` and answered with `ERROR,0,TOO_LONG`.
- Bytes outside printable ASCII (0x20–0x7E) make the whole line invalid:
  `ERROR,0,BAD_PACKET`. Blank lines are ignored.
- Fields are separated by `,` with no spaces. Keywords are case-sensitive.

## Messages

### Laptop → Arduino

| Message | Meaning | Reply |
| --- | --- | --- |
| `HELLO,1` | Start a session (protocol version 1). Resets the sequence counter. | `READY,1` |
| `PING,<seq>` | Heartbeat (the GUI sends one every 5 s). | `ACK,<seq>,OK` |
| `DISPLAY_TEST,<seq>` | Show a test pattern on the LCD. | `ACK,<seq>,OK` |
| `STATUS,<seq>,<state>` | Show a status. `state` ∈ `IDLE UNCALIBRATED CALIBRATED NO_CAMERA BUSY` | `ACK,<seq>,OK` |
| `RESULT,<seq>,<height>,<color>,<decision>,<conf>` | Show a detection result. | `ACK,<seq>,OK` |
| `HARVEST,<seq>` | Explicit actuator request (test only). | V1: `ERROR,<seq>,ACTUATORS_DISABLED` |
| `LEDS,<seq>,<top>,<bottom>` | Set the status LEDs. Each is `OFF`, `R`, `G` or `B`. Top = height, bottom = colour. | `INFO,leds:<top>,<bottom>` then `ACK,<seq>,OK` |
| `ENABLE,<seq>,<0\|1>` | `1`: power every servo that is still limp at rest (swing 0, gripper 10, buncher 0); a servo already powered by `HOLD` stays where it is. `0`: let them all go limp. `HELLO` also lets them go limp. | `INFO,actuators:ON\|OFF` then `ACK,<seq>,OK` |
| `HOLD,<seq>,<SWING\|GRIP\|BUNCH>,<angle>` | Power one limp servo holding `angle` (0-180), leaving the others alone. A servo cannot report its position: it stays still only if `angle` is where it already sits, otherwise it jumps there at full speed. Refused with `ALREADY_ON` if that servo is powered. | `INFO,servo:<name>,<angle>,HELD` then `ACK,<seq>,OK` |
| `SERVO,<seq>,<SWING\|GRIP\|BUNCH>,<angle>,<ms_per_deg>` | Move one servo. `angle` 0-180. `ms_per_deg` 0-99; 0 jumps. Refused with `ACTUATORS_DISABLED` until that servo is powered (`ENABLE` or `HOLD`). | `INFO,servo:<name>,<angle>,MOVING`, `ACK,<seq>,OK`, and later `INFO,servo:<name>,<angle>,DONE` |
| `STOP,<seq>` | Halt every servo where it is. | `INFO,servo:STOP`, `ACK,<seq>,OK`, then `INFO,servo:<name>,<angle>,STOPPED` for each servo that was moving |

### Arduino → Laptop

| Message | Meaning |
| --- | --- |
| `READY,1` | Booted (sent on every reset) or answered `HELLO`. |
| `ACK,<seq>,OK` | Command accepted and applied. |
| `ACK,<seq>,DUP` | Same `seq` as the last accepted command: acknowledged again, **not applied twice**. |
| `ERROR,<seq>,<code>` | Rejected. `seq` is `0` if it could not be read. |
| `INFO,<text>` | Diagnostics only (ignored by the protocol logic, shown in the GUI log). `INFO,lcd:<line1>\|<line2>` echoes every display update, so the firmware can be tested with no LCD attached. |

### Field grammar

```
seq      = 1*6DIGIT, value 1..999999 (0 is reserved for "unknown" in ERROR)
height   = "NA" | 1*3DIGIT [ "." DIGIT ]             ; mm, 0.0 .. 999.9; NA = not measured
color    = "BLACK" | "NON_BLACK" | "UNKNOWN"
decision = "ELIGIBLE" | "REJECT" | "UNKNOWN"
conf     = ("0" | "1") [ "." 1*2DIGIT ]              ; 0.00 .. 1.00
```

`1e2`, ` 82.5`, `82.55`, `-5`, `1.01` and `nan` are all rejected (`BAD_FIELD`). The
laptop always sends height with one decimal and confidence with two.

### Error codes

| Code | When |
| --- | --- |
| `BAD_PACKET` | Unreadable line: bad/missing sequence number, control or non-ASCII byte. |
| `BAD_FIELD` | Known command, valid `seq`, but wrong field count or an invalid field. |
| `UNKNOWN_CMD` | Unknown keyword. |
| `TOO_LONG` | More than 63 characters. |
| `STALE` | `seq` older than the last accepted one (late or reordered packet). |
| `BAD_VERSION` | `HELLO` with a protocol version other than 1. |
| `ACTUATORS_DISABLED` | `HARVEST` (always), or `SERVO` for a servo that is not powered (no `ENABLE,<seq>,1` or `HOLD` yet). |
| `ALREADY_ON` | `HOLD` for a servo that is already powered. |

## Sequence numbers and state machine

```
            power-on / USB reset
                    │
                    ▼
   ┌──────── BOOT: actuators safe idle, print INFO lines, show "ME320 READY", send READY,1
   │                │
   │                ▼
   │   IDLE (lastSeq = 0) ◄──────── HELLO,1  (any time: new session, lastSeq := 0, READY,1)
   │                │
   │      line received ──► validate ──► invalid ──► ERROR,…   (state unchanged)
   │                │
   │                ▼ valid
   │      seq == lastSeq ──► ACK,seq,DUP                       (not applied again)
   │      seq <  lastSeq ──► ERROR,seq,STALE                   (unless wrap-around)
   │      HARVEST        ──► ERROR,seq,ACTUATORS_DISABLED      (lastSeq unchanged)
   │      otherwise      ──► update display, lastSeq := seq, ACK,seq,OK
   │
   └── no bytes for 15 s ──► show "NO LAPTOP DATA / CHECK USB/APP" (until data arrives)
```

- The laptop increments `seq` for every request. `lastSeq` only advances on `ACK,…,OK`.
- **Retransmission:** if no reply arrives within `ack_timeout_s` (1 s), the laptop resends
  the *same* packet once. If the first copy had arrived, the Uno answers `ACK,<seq>,DUP`,
  so a command is never applied twice.
- **Wrap-around:** after 999999 the laptop wraps to 1. The firmware accepts a lower
  `seq` only if `lastSeq > 900000` and `seq < 100000`. Reconnecting sends `HELLO`, which
  resets the counter anyway.

## Connection procedure and the Uno auto-reset

Opening the USB serial port on an Uno toggles DTR, which **reboots the board**. The
bootloader runs for about 1–2 s before the sketch starts, and anything sent during that
time is lost. `ArduinoLink.open()` therefore:

1. Opens the port (115200 baud).
2. Waits up to `ready_timeout_s` (4 s) for the boot `READY,1`, logging `INFO` lines.
3. Sends `HELLO,1` and requires `READY,1` within 2 s. This also works when the board did
   *not* reset (e.g. a board with auto-reset disabled).
4. Fails with an explanation (wrong port, sketch not flashed, baud mismatch,
   protocol version) otherwise.

Only one program can use the port at a time: close the Arduino IDE Serial Monitor (or
`arduino-cli monitor`) before connecting from the GUI, and vice versa. Each reconnect
reboots the Uno.

## Disconnect handling

- **Laptop:** a failed write or read (cable unplugged) raises `LinkDisconnected`. The GUI
  shows **Arduino: LOST** and stops sending until you reconnect. Heartbeat `PING`s
  detect a dead link within about 5 s, even when idle.
- **Arduino:** if nothing arrives for 15 s (the GUI pings every 5 s), the LCD shows
  `NO LAPTOP DATA` / `CHECK USB/APP`. Actuators stay in their safe idle state.

## LCD text (16×2)

| Trigger | Line 1 | Line 2 |
| --- | --- | --- |
| Boot | `ME320 READY` | `WAITING LAPTOP` |
| `HELLO` | `LAPTOP LINKED` | `WAITING RESULT` |
| `RESULT,17,82.5,BLACK,ELIGIBLE,0.94` | `H 82.5 BLACK` | `ELIGIBLE c0.94` |
| `RESULT,18,NA,UNKNOWN,UNKNOWN,0.00` | `H --.- UNKNOWN` | `UNKNOWN c0.00` |
| `RESULT,…,77.5,NON_BLACK,REJECT,…` | `H 77.5 NON-BLK` | `REJECT c0.88` |
| `STATUS,…,UNCALIBRATED` | `ME320 STATUS` | `UNCALIBRATED` |
| `DISPLAY_TEST` | `ME320 LCD TEST` | `0123456789ABCDEF` |
| 15 s silence | `NO LAPTOP DATA` | `CHECK USB/APP` |

The firmware truncates every line to 16 characters (`snprintf`), and a test checks that
no generated line is longer.

## Example session

```
→ (port opened: Uno reboots)
← INFO,lcd=none (serial-only)
← INFO,actuators=disabled
← INFO,lcd:ME320 READY|WAITING LAPTOP
← READY,1
→ HELLO,1
← INFO,lcd:LAPTOP LINKED|WAITING RESULT
← READY,1
→ STATUS,1,CALIBRATED
← INFO,lcd:ME320 STATUS|CALIBRATED
← ACK,1,OK
→ RESULT,2,82.5,BLACK,ELIGIBLE,0.94
← INFO,lcd:H 82.5 BLACK|ELIGIBLE c0.94
← ACK,2,OK
→ RESULT,2,82.5,BLACK,ELIGIBLE,0.94        (retransmit after a lost ACK)
← ACK,2,DUP
→ RESULT,3,1e2,BLACK,ELIGIBLE,0.9
← ERROR,3,BAD_FIELD
→ HARVEST,4                                (only from the explicit test button)
← ERROR,4,ACTUATORS_DISABLED
→ PING,5
← ACK,5,OK
```
