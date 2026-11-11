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
  ACT_HARVEST_REQUEST,  // only produced when actuators are enabled (never in V1)
};

struct ProtoState {
  unsigned long lastSeq;  // last sequence number that was ACKed OK (0 = none)
};

struct ProtoResult {
  char reply[PROTO_LINE_MAX];          // reply line without '\n' ("" = no reply)
  ProtoAction action;
  char lcd1[PROTO_LCD_COLS + 1];       // display text, always <= 16 chars
  char lcd2[PROTO_LCD_COLS + 1];
};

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
