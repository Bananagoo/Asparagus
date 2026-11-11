// ME-320 asparagus harvester - Arduino Uno firmware, V1.
//
// Receives result packets from the laptop over USB serial, acknowledges them,
// and shows them on an optional 16x2 LCD. Protocol: docs/SERIAL_PROTOCOL.md.
//
// SAFETY (V1):
//  * A RESULT packet is a report for the display. It never moves anything.
//  * HARVEST is refused (ERROR,<seq>,ACTUATORS_DISABLED) while ENABLE_ACTUATORS is 0.
//  * No actuator pins, drivers, positions or timings are defined: the motor hardware
//    is not chosen yet. Never power motors from Uno I/O pins.
//  * Works with no display attached (serial-only mode, the default).

#include "protocol.h"

// ---------------------------------------------------------------- configuration
#ifndef USE_I2C_LCD
#define USE_I2C_LCD 0  // 1 = provisional I2C 16x2 LCD (needs "LiquidCrystal I2C" library)
#endif
#define LCD_I2C_ADDRESS 0x27  // EXAMPLE only: common backpacks use 0x27 or 0x3F; run a scanner
#define ENABLE_ACTUATORS 0    // keep 0 until grip/snap/release hardware exists and is tested
#define SERIAL_BAUD 115200
#define LAPTOP_SILENCE_MS 15000UL  // laptop pings every ~5 s; show a warning after this

#if USE_I2C_LCD
#include <LiquidCrystal_I2C.h>
#include <Wire.h>
LiquidCrystal_I2C lcd(LCD_I2C_ADDRESS, PROTO_LCD_COLS, 2);
#endif

static ProtoState state;
static LineReader reader;
static ProtoResult result;
static unsigned long lastRxMs = 0;
static bool silenceShown = false;

// ---------------------------------------------------------------- display
// With the LCD disabled the same two lines are echoed as INFO lines, which the
// laptop logs, so the firmware can be tested with nothing attached.
static void display(const char* line1, const char* line2) {
#if USE_I2C_LCD
  char padded[PROTO_LCD_COLS + 1];
  lcd.setCursor(0, 0);
  snprintf(padded, sizeof(padded), "%-16s", line1);
  lcd.print(padded);
  lcd.setCursor(0, 1);
  snprintf(padded, sizeof(padded), "%-16s", line2);
  lcd.print(padded);
#endif
  Serial.print(F("INFO,lcd:"));
  Serial.print(line1);
  Serial.print('|');
  Serial.println(line2);
}

// ---------------------------------------------------------------- actuators
// Named placeholders only. Each returns false ("not done") until real hardware,
// wiring, power and safety limits are designed and tested.
static void actuatorsSafeIdle() {
  // Future: put every actuator output into its safe, de-energised state.
}
static bool grip() { return false; }
static bool snapOrSwing() { return false; }
static bool release() { return false; }

static void handleHarvestRequest(unsigned long seq) {
  // Only reachable when ENABLE_ACTUATORS is 1. Still refuses in V1 because the
  // placeholders do nothing; replace with a real, tested sequence.
  bool ok = grip() && snapOrSwing() && release();
  actuatorsSafeIdle();
  char reply[PROTO_LINE_MAX];
  snprintf(reply, sizeof(reply), ok ? "ACK,%lu,OK" : "ERROR,%lu,ACTUATORS_DISABLED", seq);
  Serial.println(reply);
}

// ---------------------------------------------------------------- main
void setup() {
  actuatorsSafeIdle();
  Serial.begin(SERIAL_BAUD);
  proto_init(&state);
  reader_init(&reader);
#if USE_I2C_LCD
  lcd.init();
  lcd.backlight();
  Serial.println(F("INFO,lcd=i2c"));
#else
  Serial.println(F("INFO,lcd=none (serial-only)"));
#endif
  Serial.println(ENABLE_ACTUATORS ? F("INFO,actuators=ENABLED") : F("INFO,actuators=disabled"));
  display("ME320 READY", "WAITING LAPTOP");
  Serial.print(F("READY,"));
  Serial.println(PROTO_VERSION);
  lastRxMs = millis();
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    lastRxMs = millis();
    silenceShown = false;
    if (!reader_feed(&reader, c, &state, ENABLE_ACTUATORS, &result)) continue;
    if (result.action == ACT_SHOW) display(result.lcd1, result.lcd2);
    if (result.action == ACT_HARVEST_REQUEST) handleHarvestRequest(state.lastSeq);
    if (result.reply[0] != '\0') Serial.println(result.reply);
  }
  if (!silenceShown && millis() - lastRxMs > LAPTOP_SILENCE_MS) {
    display("NO LAPTOP DATA", "CHECK USB/APP");
    silenceShown = true;
  }
}
