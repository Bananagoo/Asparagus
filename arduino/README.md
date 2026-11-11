# Arduino Uno firmware (V1)

`me320_harvester/` is the sketch for the Arduino Uno. It receives result packets from
the laptop over USB serial, acknowledges them, and shows them on an **optional** 16×2
LCD. The protocol is specified in [`../docs/SERIAL_PROTOCOL.md`](../docs/SERIAL_PROTOCOL.md).

| File | Purpose |
| --- | --- |
| `me320_harvester/me320_harvester.ino` | Serial I/O, display, laptop-silence watchdog, actuator placeholders |
| `me320_harvester/protocol.h/.cpp` | Protocol core: framing, parsing, sequence rules, LCD text. Plain C++, no Arduino headers |
| `host_test/host_main.cpp` | Builds the same core on the laptop for automated tests (not uploaded to the Uno) |

## Safety in V1

- **Serial-only by default.** It works with nothing attached; display text is echoed as
  `INFO,lcd:…` lines.
- `ENABLE_ACTUATORS` is `0`. `HARVEST` is answered with `ERROR,<seq>,ACTUATORS_DISABLED`.
  It cannot be enabled with a build flag, only by editing the sketch on purpose.
- **`RESULT` never moves anything**, even if it says `ELIGIBLE`.
- `grip()`, `snapOrSwing()`, `release()` and `actuatorsSafeIdle()` are **named
  placeholders only**. No pins, drivers, positions or timings are defined, because the
  motors and drivers have not been chosen.
- **Never power motors or servos from Uno I/O or 5 V pins.** Use a separate supply
  sized for the stall current (the course supply is 3–6 V at 1 A; 3 A may be available),
  a driver, and a common ground. Design and test this before setting
  `ENABLE_ACTUATORS 1`.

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
flash and 38% of RAM; with the LCD it uses 27% of flash and 50% of RAM. **It has not yet been
uploaded to or run on a physical Uno.**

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
