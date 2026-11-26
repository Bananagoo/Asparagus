// LED wiring test for docs/SETUP_GROUND_TRUTH.md.
// Lights one pin at a time for 2 s and prints what SHOULD be lit.
// Open the Serial Monitor at 115200 baud and compare with what you see.

const uint8_t PINS[] = {2, 3, 4, 5, 6, 7};
const char *const EXPECTED[] = {
  "LED 1 (bottom, colour) RED",
  "LED 1 (bottom, colour) GREEN",
  "LED 1 (bottom, colour) BLUE",
  "LED 2 (top, height) RED",
  "LED 2 (top, height) GREEN",
  "LED 2 (top, height) BLUE",
};
const uint8_t N = sizeof(PINS) / sizeof(PINS[0]);

void setup() {
  Serial.begin(115200);
  for (uint8_t i = 0; i < N; i++) {
    pinMode(PINS[i], OUTPUT);
    digitalWrite(PINS[i], LOW);
  }
}

void loop() {
  for (uint8_t i = 0; i < N; i++) {
    Serial.print("Pin D");
    Serial.print(PINS[i]);
    Serial.print(" HIGH -> expect ");
    Serial.println(EXPECTED[i]);
    digitalWrite(PINS[i], HIGH);
    delay(2000);
    digitalWrite(PINS[i], LOW);
    delay(500);
  }
  Serial.println("--- all off, repeating ---");
  delay(1500);
}
