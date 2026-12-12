# Arduino Uno firmware (V1)

`me320_harvester/` is the sketch for the Arduino Uno. It carries out the laptop's commands
over USB serial: the two status LEDs, the three servos (swing D11, gripper D12, buncher
D10) and an **optional** 16×2 LCD. The laptop decides everything, including the order of
the pick moves. The protocol is specified in [`../docs/SERIAL_PROTOCOL.md`](../docs/SERIAL_PROTOCOL.md).

| File | Purpose |
| --- | --- |
| `me320_harvester/me320_harvester.ino` | Serial I/O, LEDs, servos, display, laptop-silence watchdog |
| `me320_harvester/protocol.h/.cpp` | Protocol core: framing, parsing, sequence rules, LCD text. Plain C++, no Arduino headers |
| `host_test/host_main.cpp` | Builds the same core on the laptop for automated tests (not uploaded to the Uno) |

## Safety

- **Serial-only display by default.** It works with nothing attached; display text is
  echoed as `INFO,lcd:…` lines.
- `ENABLE_ACTUATORS` is `1` (servo support built in). The servos are **limp** at power-up
  and after every `HELLO`; a servo moves only after `ENABLE` or `HOLD` has powered it,
  and `STOP` halts every servo where it is.
- **`RESULT` never moves anything**, even if it says `ELIGIBLE`. The old single
  `HARVEST` command is still refused (`ACTUATORS_DISABLED`): the laptop sends the pick
  as separate `SERVO` moves.
- **Never power the servos from the Uno's 5 V or I/O pins.** They run from a separate
  5-6 V supply whose ground is connected to the Uno's ground.

## Build and flash with arduino-cli (macOS)

```bash
brew install arduino-cli                      # once
arduino-cli core update-index
arduino-cli core install arduino:avr          # Uno board support (once)

# compile (serial-only, the default)
arduino-cli compile --fqbn arduino:avr:uno arduino/me320_harvester

# find the Uno's port: on macOS it looks like /dev/cu.usbmodemXXXX (or cu.usbserial-XXXX for CH340 clones)
arduino-cli board list

# upload (close the GUI / any Serial Monitor first: only one program can use the port)
arduino-cli upload -p /dev/cu.usbmodemXXXX --fqbn arduino:avr:uno arduino/me320_harvester

# optional: watch the serial output by hand, then type e.g. HELLO,1  or  PING,1
arduino-cli monitor -p /dev/cu.usbmodemXXXX -c baudrate=115200
```

Last verified compile (arduino-cli 1.6.0, arduino:avr 1.8.8): serial-only uses 18% of
flash and 38% of RAM; with the LCD it uses 27% of flash and 50% of RAM. On 2026-12-11 the three-motor build was running on the team's Uno: it answered
`HELLO`, `HOLD` and `SERVO` over USB as expected. Whether the servos then moved was not
observed by the software.

**Arduino IDE alternative:** open `me320_harvester/me320_harvester.ino`, select
*Tools → Board → Arduino Uno* and the `/dev/cu.usbmodem…` port, then click Upload.

## Optional I²C 16×2 LCD (provisional)

The team's LCD model is **not yet known**. The sketch supports a common **PCF8574 I²C
backpack** as one option. It is not an assumption about your hardware.

1. Install the library (version tested for compiling):
   ```bash
   arduino-cli lib install "LiquidCrystal I2C@1.1.2"     # by Frank de Brabander
   ```
   (Arduino IDE: *Library Manager → "LiquidCrystal I2C" by Frank de Brabander*.)
2. In `me320_harvester.ino` set `#define USE_I2C_LCD 1`. Or, without editing:
   ```bash
   arduino-cli compile --fqbn arduino:avr:uno \
     --build-property "compiler.cpp.extra_flags=-DUSE_I2C_LCD=1" arduino/me320_harvester
   ```
3. Wire the backpack: **GND→GND, VCC→5V, SDA→A4, SCL→A5** (Uno R3 also has SDA/SCL pins
   by AREF). Check your module's voltage and pin labels first.
4. Find the I²C address. `0x27` is only a common example; many backpacks use `0x3F`. Use
   an I²C scanner: in the Arduino IDE open *File → Examples → Wire → i2c_scanner* (or any
   "I2C scanner" sketch), upload it, and open the Serial Monitor at 9600 baud. Put the
   reported address in `LCD_I2C_ADDRESS`, then re-upload `me320_harvester`.
5. **Blank or blocky display:** adjust the contrast potentiometer on the backpack.

A parallel (non-I²C) LCD would need the built-in `LiquidCrystal` library and 6+ pins.
Add it inside `display()` once the model and pins are known.

## Testing without hardware

- `uv run pytest tests/test_firmware_host.py` compiles `protocol.cpp` with the Mac's
  `c++` and checks it against the Python simulator (`me320_sensing/arduino_sim.py`).
- In the GUI, choose the **SIMULATED** port to exercise the whole serial path with no Uno.
