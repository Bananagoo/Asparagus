// ME-320 serial protocol core. See protocol.h and docs/SERIAL_PROTOCOL.md.
// Mirrored in Python by me320_sensing/arduino_sim.py; tests check both agree.
#include "protocol.h"

#include <stdio.h>
#include <string.h>

#define MAX_TOKENS 8
#define SEQ_WRAP_HIGH 900000UL  // seq may wrap 999999 -> 1 (see docs)
#define SEQ_WRAP_LOW 100000UL

static const char* const STATUS_STATES[] = {"IDLE", "UNCALIBRATED", "CALIBRATED", "NO_CAMERA",
                                            "BUSY"};
static const char* const COLORS[] = {"BLACK", "NON_BLACK", "UNKNOWN"};
static const char* const COLOR_LCD[] = {"BLACK", "NON-BLK", "UNKNOWN"};
static const char* const DECISIONS[] = {"ELIGIBLE", "REJECT", "UNKNOWN"};
const char* const PROTO_LED_NAMES[] = {"OFF", "R", "G", "B"};
const char* const PROTO_SERVO_NAMES[] = {"SWING", "GRIP", "BUNCH"};

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

void proto_init(ProtoState* state) {
  state->lastSeq = 0;
  state->powered = 0;
}

void reader_init(LineReader* reader) {
  reader->len = 0;
  reader->overflow = false;
  reader->bad = false;
  reader->buf[0] = '\0';
}

static void clear(ProtoResult* out) {
  out->reply[0] = '\0';
  out->action = ACT_NONE;
  out->lcd1[0] = '\0';
  out->lcd2[0] = '\0';
  out->info[0] = '\0';
  out->arg1 = out->arg2 = out->arg3 = 0;
}

static void reply_error(ProtoResult* out, unsigned long seq, const char* code) {
  snprintf(out->reply, PROTO_LINE_MAX, "ERROR,%lu,%s", seq, code);
}

static void reply_ack(ProtoResult* out, unsigned long seq, const char* status) {
  snprintf(out->reply, PROTO_LINE_MAX, "ACK,%lu,%s", seq, status);
}

static void show(ProtoResult* out, const char* l1, const char* l2) {
  out->action = ACT_SHOW;
  snprintf(out->lcd1, sizeof(out->lcd1), "%s", l1);  // snprintf truncates to 16 chars
  snprintf(out->lcd2, sizeof(out->lcd2), "%s", l2);
}

static bool is_digit(char c) { return c >= '0' && c <= '9'; }

static bool all_digits(const char* s, size_t min_len, size_t max_len) {
  size_t n = strlen(s);
  if (n < min_len || n > max_len) return false;
  for (size_t i = 0; i < n; i++)
    if (!is_digit(s[i])) return false;
  return true;
}

// Decimal number of 1..max_digits digits with no leading zero (except "0"), <= max.
static bool parse_small(const char* s, size_t max_digits, int max, int* value) {
  if (!all_digits(s, 1, max_digits) || (s[0] == '0' && s[1] != '\0')) return false;
  int v = 0;
  for (const char* p = s; *p; p++) v = v * 10 + (*p - '0');
  if (v > max) return false;
  *value = v;
  return true;
}

// Sequence number: 1-6 digits, not zero.
static bool parse_seq(const char* s, unsigned long* seq) {
  if (!all_digits(s, 1, 6)) return false;
  unsigned long v = 0;
  for (const char* p = s; *p; p++) v = v * 10 + (unsigned long)(*p - '0');
  if (v == 0) return false;
  *seq = v;
  return true;
}

static int index_in(const char* s, const char* const* list, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (strcmp(s, list[i]) == 0) return (int)i;
  return -1;
}

// height = "NA" | 1*3DIGIT [ "." DIGIT ]   (0.0 .. 999.9 mm)
static bool valid_height(const char* s) {
  if (strcmp(s, "NA") == 0) return true;
  const char* dot = strchr(s, '.');
  if (dot == NULL) return all_digits(s, 1, 3);
  size_t int_len = (size_t)(dot - s);
  if (int_len < 1 || int_len > 3 || strlen(dot + 1) != 1 || !is_digit(dot[1])) return false;
  for (size_t i = 0; i < int_len; i++)
    if (!is_digit(s[i])) return false;
  return true;
}

// conf = ("0" | "1") [ "." 1*2DIGIT ], value <= 1
static bool valid_conf(const char* s) {
  if (s[0] != '0' && s[0] != '1') return false;
  if (s[1] == '\0') return true;
  if (s[1] != '.' || !all_digits(s + 2, 1, 2)) return false;
  if (s[0] == '1')
    for (const char* p = s + 2; *p; p++)
      if (*p != '0') return false;
  return true;
}

static bool seq_is_newer(unsigned long seq, unsigned long last) {
  if (seq > last) return true;
  return last > SEQ_WRAP_HIGH && seq < SEQ_WRAP_LOW;  // wrapped around
}

void proto_handle_line(ProtoState* state, char* line, bool actuatorsEnabled, ProtoResult* out) {
  clear(out);
  if (line[0] == '\0') return;  // blank line: ignore

  char* tok[MAX_TOKENS];
  int n = 0;
  char* p = line;
  tok[n++] = p;
  for (; *p; p++) {
    if (*p == ',') {
      *p = '\0';
      if (n == MAX_TOKENS) {
        n++;  // too many fields: remember, stop splitting
        break;
      }
      tok[n++] = p + 1;
    }
  }
  const char* cmd = tok[0];
  unsigned long seq = 0;

  if (strcmp(cmd, "HELLO") == 0) {
    if (n != 2 || !all_digits(tok[1], 1, 3)) {
      reply_error(out, 0, "BAD_PACKET");
    } else if (strcmp(tok[1], "1") != 0) {
      reply_error(out, 0, "BAD_VERSION");
    } else {
      state->lastSeq = 0;  // new laptop session
      state->powered = 0;  // servos must be powered again, on purpose
      snprintf(out->reply, PROTO_LINE_MAX, "READY,%d", PROTO_VERSION);
      show(out, "LAPTOP LINKED", "WAITING RESULT");
    }
    return;
  }

  int expected;
  if (strcmp(cmd, "PING") == 0 || strcmp(cmd, "DISPLAY_TEST") == 0 ||
      strcmp(cmd, "HARVEST") == 0 || strcmp(cmd, "STOP") == 0) {
    expected = 2;
  } else if (strcmp(cmd, "STATUS") == 0 || strcmp(cmd, "ENABLE") == 0) {
    expected = 3;
  } else if (strcmp(cmd, "LEDS") == 0 || strcmp(cmd, "HOLD") == 0) {
    expected = 4;
  } else if (strcmp(cmd, "SERVO") == 0) {
    expected = 5;
  } else if (strcmp(cmd, "RESULT") == 0) {
    expected = 6;
  } else {
    if (n < 2 || !parse_seq(tok[1], &seq)) seq = 0;
    reply_error(out, seq, "UNKNOWN_CMD");
    return;
  }
  if (n < 2 || !parse_seq(tok[1], &seq)) {
    reply_error(out, 0, "BAD_PACKET");
    return;
  }
  if (n != expected) {
    reply_error(out, seq, "BAD_FIELD");
    return;
  }
  int color = -1, decision = -1;
  if (strcmp(cmd, "STATUS") == 0 && index_in(tok[2], STATUS_STATES, COUNT(STATUS_STATES)) < 0) {
    reply_error(out, seq, "BAD_FIELD");
    return;
  }
  if (strcmp(cmd, "RESULT") == 0) {
    color = index_in(tok[3], COLORS, COUNT(COLORS));
    decision = index_in(tok[4], DECISIONS, COUNT(DECISIONS));
    if (!valid_height(tok[2]) || color < 0 || decision < 0 || !valid_conf(tok[5])) {
      reply_error(out, seq, "BAD_FIELD");
      return;
    }
  }

  int a1 = 0, a2 = 0, a3 = 0;
  if (strcmp(cmd, "LEDS") == 0) {
    a1 = index_in(tok[2], PROTO_LED_NAMES, COUNT(PROTO_LED_NAMES));
    a2 = index_in(tok[3], PROTO_LED_NAMES, COUNT(PROTO_LED_NAMES));
    if (a1 < 0 || a2 < 0) {
      reply_error(out, seq, "BAD_FIELD");
      return;
    }
  }
  if (strcmp(cmd, "ENABLE") == 0 && !parse_small(tok[2], 1, 1, &a1)) {
    reply_error(out, seq, "BAD_FIELD");
    return;
  }
  if (strcmp(cmd, "HOLD") == 0) {
    a1 = index_in(tok[2], PROTO_SERVO_NAMES, COUNT(PROTO_SERVO_NAMES));
    if (a1 < 0 || !parse_small(tok[3], 3, SERVO_MAX_DEG, &a2)) {
      reply_error(out, seq, "BAD_FIELD");
      return;
    }
  }
  if (strcmp(cmd, "SERVO") == 0) {
    a1 = index_in(tok[2], PROTO_SERVO_NAMES, COUNT(PROTO_SERVO_NAMES));
    if (a1 < 0 || !parse_small(tok[3], 3, SERVO_MAX_DEG, &a2) ||
        !parse_small(tok[4], 2, SERVO_MAX_MS_PER_DEG, &a3)) {
      reply_error(out, seq, "BAD_FIELD");
      return;
    }
  }

  // Sequence rules: same number again = duplicate (acknowledged, not re-applied).
  if (seq == state->lastSeq) {
    reply_ack(out, seq, "DUP");
    return;
  }
  if (!seq_is_newer(seq, state->lastSeq)) {
    reply_error(out, seq, "STALE");
    return;
  }

  if (strcmp(cmd, "HARVEST") == 0) {
    if (!actuatorsEnabled) {  // V1: always this branch
      reply_error(out, seq, "ACTUATORS_DISABLED");
      return;
    }
    out->action = ACT_HARVEST_REQUEST;  // future hardware; firmware decides the reply
  } else if (strcmp(cmd, "LEDS") == 0) {
    out->action = ACT_LEDS;
    snprintf(out->info, PROTO_LINE_MAX, "leds:%s,%s", PROTO_LED_NAMES[a1], PROTO_LED_NAMES[a2]);
  } else if (strcmp(cmd, "ENABLE") == 0) {
    if (a1 == 1 && !actuatorsEnabled) {  // firmware built without servo hardware
      reply_error(out, seq, "ACTUATORS_DISABLED");
      return;
    }
    state->powered = a1 == 1 ? (uint8_t)((1 << SERVO_COUNT) - 1) : 0;
    out->action = ACT_ENABLE;
    snprintf(out->info, PROTO_LINE_MAX, "actuators:%s", a1 == 1 ? "ON" : "OFF");
  } else if (strcmp(cmd, "HOLD") == 0) {
    if (!actuatorsEnabled) {
      reply_error(out, seq, "ACTUATORS_DISABLED");
      return;
    }
    if (state->powered & (1 << a1)) {  // a second HOLD would make it jump
      reply_error(out, seq, "ALREADY_ON");
      return;
    }
    state->powered |= (uint8_t)(1 << a1);
    out->action = ACT_HOLD;
    snprintf(out->info, PROTO_LINE_MAX, "servo:%s,%d,HELD", PROTO_SERVO_NAMES[a1], a2);
  } else if (strcmp(cmd, "SERVO") == 0) {
    if (!actuatorsEnabled || !(state->powered & (1 << a1))) {
      reply_error(out, seq, "ACTUATORS_DISABLED");
      return;
    }
    out->action = ACT_SERVO;
    snprintf(out->info, PROTO_LINE_MAX, "servo:%s,%d,MOVING", PROTO_SERVO_NAMES[a1], a2);
  } else if (strcmp(cmd, "STOP") == 0) {
    out->action = ACT_STOP;
    snprintf(out->info, PROTO_LINE_MAX, "servo:STOP");
  } else if (strcmp(cmd, "DISPLAY_TEST") == 0) {
    show(out, "ME320 LCD TEST", "0123456789ABCDEF");
  } else if (strcmp(cmd, "STATUS") == 0) {
    show(out, "ME320 STATUS", tok[2]);
  } else if (strcmp(cmd, "RESULT") == 0) {
    char l1[PROTO_LCD_COLS + 8];
    char l2[PROTO_LCD_COLS + 8];
    const char* h = strcmp(tok[2], "NA") == 0 ? "--.-" : tok[2];
    snprintf(l1, sizeof(l1), "H %s %s", h, COLOR_LCD[color]);
    snprintf(l2, sizeof(l2), "%s c%s", DECISIONS[decision], tok[5]);
    show(out, l1, l2);
  }
  out->arg1 = a1;
  out->arg2 = a2;
  out->arg3 = a3;
  state->lastSeq = seq;
  if (out->action != ACT_HARVEST_REQUEST) reply_ack(out, seq, "OK");
}

bool reader_feed(LineReader* reader, char c, ProtoState* state, bool actuatorsEnabled,
                 ProtoResult* out) {
  if (c == '\r') return false;  // tolerate CRLF line endings
  if (c == '\n') {
    clear(out);
    if (reader->overflow) {
      reply_error(out, 0, "TOO_LONG");
    } else if (reader->bad) {
      reply_error(out, 0, "BAD_PACKET");
    } else {
      reader->buf[reader->len] = '\0';
      proto_handle_line(state, reader->buf, actuatorsEnabled, out);
    }
    reader_init(reader);
    return true;
  }
  if (c < 0x20 || c > 0x7E) {
    reader->bad = true;
    return false;
  }
  if (reader->len >= PROTO_LINE_MAX - 1) {
    reader->overflow = true;
    return false;
  }
  reader->buf[reader->len++] = c;
  return false;
}
