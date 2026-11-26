// Host (laptop) harness for the firmware protocol core: reads bytes from stdin and
// prints exactly what me320_harvester.ino would print over serial (minus boot lines).
// Used by tests/test_firmware_host.py; not part of the Arduino build.
#include <stdio.h>
#include <string.h>

#include "../me320_harvester/protocol.h"

int main(int argc, char** argv) {
  bool actuators = argc > 1 && strcmp(argv[1], "--actuators") == 0;
  ProtoState state;
  LineReader reader;
  ProtoResult result;
  proto_init(&state);
  reader_init(&reader);
  int ch;
  while ((ch = getchar()) != EOF) {
    if (!reader_feed(&reader, (char)ch, &state, actuators, &result)) continue;
    if (result.action == ACT_SHOW) printf("INFO,lcd:%s|%s\n", result.lcd1, result.lcd2);
    if (result.action == ACT_HARVEST_REQUEST)  // placeholders do nothing -> refused
      printf("ERROR,%lu,ACTUATORS_DISABLED\n", state.lastSeq);
    if (result.info[0] != '\0') printf("INFO,%s\n", result.info);
    if (result.reply[0] != '\0') printf("%s\n", result.reply);
    if (result.action == ACT_SERVO)  // no real motor here: the move completes at once
      printf("INFO,servo:%s,%d,DONE\n", PROTO_SERVO_NAMES[result.arg1], result.arg2);
  }
  return 0;
}
