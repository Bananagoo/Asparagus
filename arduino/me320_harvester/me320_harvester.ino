// ME-320 asparagus harvester - Arduino Uno firmware.
//
// The laptop decides everything; this sketch carries out its commands over USB serial:
// status LEDs, three servos (swing, wrap, tip), and an optional 16x2 LCD.
// Protocol: docs/SERIAL_PROTOCOL.md. Wiring: docs/SETUP_GROUND_TRUTH.md.
//
// SAFETY:
//  * A RESULT packet is a report for the display. It never moves anything.
//  * The servos are limp at power-up and after every HELLO. They are powered only by
//    ENABLE,<seq>,1, which puts all three at their rest angles (all 0 for now).
//  * SERVO moves are refused until then, and angles outside the tested range are
//    rejected. STOP halts every servo where it is.
//  * Power the servos from the external 5-6 V supply with a shared ground, never from
//    the Uno's 5V pin or its I/O pins.
//  * Works with no display attached (serial-only mode, the default).

#include <Servo.h>

#include "protocol.h"

// ---------------------------------------------------------------- configuration
#ifndef USE_I2C_LCD
#define USE_I2C_LCD 0  // 1 = provisional I2C 16x2 LCD (needs "LiquidCrystal I2C" library)
#endif
#define LCD_I2C_ADDRESS 0x27  // EXAMPLE only: common backpacks use 0x27 or 0x3F; run a scanner
#define ENABLE_ACTUATORS 1    // 0 = build without servo support (ENABLE is then refused)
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

// LED pins as {red, green, blue}; HIGH = on (verified 2026-11-26).
static const uint8_t LED_TOP_PINS[3] = {5, 6, 7};     // LED 2, top: height
static const uint8_t LED_BOTTOM_PINS[3] = {2, 3, 4};  // LED 1, bottom: colour

// Servos, indexed by ProtoServo: swing (whacks the spear off), wrap (elastic), tip
// (tips the bunch holder over and out).
// Swing on D11 was verified on the robot 2026-11-26. WRAP on D12 and TIP on D10 are
// PLACEHOLDERS: check them against the wiring before enabling the arm.
static const uint8_t SERVO_PINS[SERVO_COUNT] = {11, 12, 10};
// Rest angles are PLACEHOLDERS for wrap and tip: set them to the mechanisms' real rest
// positions, because ENABLE drives every servo here at once.
static const uint8_t SERVO_REST_DEG[SERVO_COUNT] = {0, 0, 0};

struct Axis {
  Servo servo;
  int angle;               // last angle written
  int target;
  uint8_t msPerDeg;        // 0 = jump straight to the target
  unsigned long lastStepMs;
  bool moving;
};
static Axis axes[SERVO_COUNT];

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

// ---------------------------------------------------------------- LEDs
static void setLed(const uint8_t pins[3], int color) {
  for (uint8_t i = 0; i < 3; i++) digitalWrite(pins[i], color == (int)i + 1 ? HIGH : LOW);
}

// ---------------------------------------------------------------- servos
static void reportServo(uint8_t i, const __FlashStringHelper* what) {
  Serial.print(F("INFO,servo:"));
  Serial.print(PROTO_SERVO_NAMES[i]);
  Serial.print(',');
  Serial.print(axes[i].angle);
  Serial.print(',');
  Serial.println(what);
}

// Power the servos at their rest angles, or let them go limp.
static void setServosEnabled(bool on) {
  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    Axis& a = axes[i];
    a.moving = false;
    if (on && !a.servo.attached()) {
      a.angle = a.target = SERVO_REST_DEG[i];
      a.servo.write(a.angle);  // set the pulse before attaching: no jump to 90
      a.servo.attach(SERVO_PINS[i]);
    } else if (!on && a.servo.attached()) {
      a.servo.detach();
    }
  }
}

static void startMove(uint8_t i, int target, uint8_t msPerDeg) {
  Axis& a = axes[i];
  a.target = target;
  a.msPerDeg = msPerDeg;
  a.lastStepMs = millis();
  a.moving = true;
}

static void stopServos() {
  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    if (!axes[i].moving) continue;
    axes[i].moving = false;
    axes[i].target = axes[i].angle;
    reportServo(i, F("STOPPED"));
  }
}

// Advance every moving servo; called continuously from loop().
static void stepServos() {
  unsigned long now = millis();
  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    Axis& a = axes[i];
    if (!a.moving) continue;
    if (a.msPerDeg == 0) {
      a.angle = a.target;
    } else {
      int steps = (int)((now - a.lastStepMs) / a.msPerDeg);
      if (steps == 0) continue;
      a.lastStepMs += (unsigned long)steps * a.msPerDeg;
      int remaining = a.target - a.angle;
      if (abs(remaining) < steps) steps = abs(remaining);
      a.angle += remaining > 0 ? steps : -steps;
    }
    a.servo.write(a.angle);
    if (a.angle == a.target) {
      a.moving = false;
      reportServo(i, F("DONE"));
    }
  }
}

static void handleHarvestRequest(unsigned long seq) {
  // Legacy single-shot command: the laptop sequences SERVO moves instead.
  char reply[PROTO_LINE_MAX];
  snprintf(reply, sizeof(reply), "ERROR,%lu,ACTUATORS_DISABLED", seq);
  Serial.println(reply);
}

// ---------------------------------------------------------------- main
void setup() {
  for (uint8_t i = 0; i < 3; i++) {
    pinMode(LED_TOP_PINS[i], OUTPUT);
    pinMode(LED_BOTTOM_PINS[i], OUTPUT);
  }
  setLed(LED_TOP_PINS, LED_OFF);
  setLed(LED_BOTTOM_PINS, LED_OFF);
  setServosEnabled(false);  // limp until the laptop enables them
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
  Serial.println(ENABLE_ACTUATORS ? F("INFO,actuators=available (send ENABLE)")
                                  : F("INFO,actuators=not built in"));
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
    if (result.action == ACT_LEDS) {
      setLed(LED_TOP_PINS, result.arg1);
      setLed(LED_BOTTOM_PINS, result.arg2);
    }
    if (result.info[0] != '\0') {
      Serial.print(F("INFO,"));
      Serial.println(result.info);
    }
    if (result.reply[0] != '\0') Serial.println(result.reply);
    if (result.action == ACT_STOP) stopServos();
    if (result.action == ACT_SERVO) startMove(result.arg1, result.arg2, result.arg3);
    // ENABLE and HELLO both change state.enabled: keep the servos in step with it.
    if (state.enabled != axes[0].servo.attached()) setServosEnabled(state.enabled);
  }
  stepServos();
  if (!silenceShown && millis() - lastRxMs > LAPTOP_SILENCE_MS) {
    display("NO LAPTOP DATA", "CHECK USB/APP");
    silenceShown = true;
  }
}
