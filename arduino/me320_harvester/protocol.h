// ME-320 serial protocol core (see docs/SERIAL_PROTOCOL.md).
//
// Plain C++ with no Arduino dependencies, so the exact same code is compiled for
// the Uno and on the laptop for automated tests (arduino/host_test/).
// Bounded char buffers only: no String, no heap allocation.
#ifndef ME320_PROTOCOL_H
#define ME320_PROTOCOL_H

#include <stdint.h>

#define PROTO_VERSION 1
#define PROTO_LINE_MAX 64  // buffer incl. terminator: max 63 visible chars per line
#define PROTO_LCD_COLS 16

enum ProtoAction {
  ACT_NONE = 0,         // nothing to show (error, duplicate, ping)
  ACT_SHOW,             // update the display with lcd1/lcd2
  ACT_HARVEST_REQUEST,  // legacy single-shot request: still always refused
  ACT_LEDS,             // set the two status LEDs: arg1 = top, arg2 = bottom (ProtoLed)
  ACT_ENABLE,           // arg1 = 1: power the limp servos at rest, 0: let all go limp
  ACT_HOLD,             // power servo arg1 (ProtoServo) holding arg2 degrees: no move
  ACT_SERVO,            // move servo arg1 (ProtoServo) to arg2 degrees at arg3 ms/degree
  ACT_STOP,             // halt every servo where it is
};

enum ProtoLed { LED_OFF = 0, LED_R, LED_G, LED_B };
enum ProtoServo { SERVO_SWING = 0, SERVO_GRIP, SERVO_BUNCH, SERVO_COUNT };

#define SERVO_MAX_DEG 180
#define GRIP_REST_DEG 10  // gripper open: where ENABLE powers it (any angle 0-180 is accepted)
#define SERVO_MAX_MS_PER_DEG 99

struct ProtoState {
  unsigned long lastSeq;  // last sequence number that was ACKed OK (0 = none)
  uint8_t powered;        // bit i set: servo i is powered (ENABLE / HOLD); cleared by HELLO
};

struct ProtoResult {
  char reply[PROTO_LINE_MAX];          // reply line without '\n' ("" = no reply)
  ProtoAction action;
  char lcd1[PROTO_LCD_COLS + 1];       // display text, always <= 16 chars
  char lcd2[PROTO_LCD_COLS + 1];
  char info[PROTO_LINE_MAX];           // INFO line to print before the reply ("" = none)
  int arg1, arg2, arg3;                // see ProtoAction
};

extern const char* const PROTO_LED_NAMES[];    // indexed by ProtoLed
extern const char* const PROTO_SERVO_NAMES[];  // indexed by ProtoServo

// Character-level framing: collects bytes until '\n'.
struct LineReader {
  char buf[PROTO_LINE_MAX];
  uint8_t len;
  bool overflow;  // line longer than 63 chars: rejected as TOO_LONG
  bool bad;       // control or non-ASCII byte: rejected as BAD_PACKET
};

void proto_init(ProtoState* state);
void reader_init(LineReader* reader);

// Feed one byte. Returns true when a complete line was processed into `out`
// (out->reply may still be empty, e.g. for a blank line).
bool reader_feed(LineReader* reader, char c, ProtoState* state, bool actuatorsEnabled,
                 ProtoResult* out);

// Process one complete line (no '\n'). `line` is modified (tokenised in place).
void proto_handle_line(ProtoState* state, char* line, bool actuatorsEnabled, ProtoResult* out);

#endif
