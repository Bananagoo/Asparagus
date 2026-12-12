"""Compile the REAL firmware protocol core (arduino/me320_harvester/protocol.cpp) for
the laptop and check it against the Python SimulatedFirmware, byte for byte.

This is how the firmware's parser, sequence rules and LCD text are tested without
an Uno. Skipped if no C++ compiler is installed."""

import random
import shutil
import subprocess
from pathlib import Path

import pytest

from me320_sensing.arduino_sim import SimulatedFirmware

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler for the host build")


@pytest.fixture(scope="module")
def host_binary(tmp_path_factory):
    out = tmp_path_factory.mktemp("fw") / "proto_host"
    cmd = [
        CXX,
        "-std=c++11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-o",
        str(out),
        str(ROOT / "arduino/host_test/host_main.cpp"),
        str(ROOT / "arduino/me320_harvester/protocol.cpp"),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def run_firmware(binary: Path, data: bytes, actuators: bool = False) -> list[str]:
    args = [str(binary)] + (["--actuators"] if actuators else [])
    result = subprocess.run(args, input=data, capture_output=True, check=True, timeout=10)
    return result.stdout.decode("ascii").splitlines()


def run_python(data: bytes, actuators: bool = False) -> list[str]:
    return SimulatedFirmware(actuators).feed(data)


CORPUS = [
    b"HELLO,1\n",
    b"HELLO,2\n",
    b"HELLO,x\n",
    b"HELLO\n",
    b"RESULT,17,82.5,BLACK,ELIGIBLE,0.94\n",
    b"RESULT,17,82.5,BLACK,ELIGIBLE,0.94\n",  # duplicate -> DUP
    b"RESULT,16,82.5,BLACK,ELIGIBLE,0.94\n",  # older -> STALE
    b"RESULT,18,NA,UNKNOWN,UNKNOWN,0.00\n",
    b"RESULT,19,999.9,NON_BLACK,REJECT,1.00\n",
    b"RESULT,20,80.0,BLACK,REJECT,1\n",
    b"RESULT,21,1e2,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,22, 82.5,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,23,82.55,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,24,1000,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,25,-5,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,26,82.5,GREEN,ELIGIBLE,0.9\n",
    b"RESULT,27,82.5,BLACK,HARVEST,0.9\n",
    b"RESULT,28,82.5,BLACK,ELIGIBLE,1.01\n",
    b"RESULT,29,82.5,BLACK,ELIGIBLE,1.00\n",
    b"RESULT,30,82.5,BLACK,ELIGIBLE,0.999\n",
    b"RESULT,31,82.5,BLACK,ELIGIBLE\n",
    b"RESULT,32,82.5,BLACK,ELIGIBLE,0.9,extra\n",
    b"RESULT,0,82.5,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,0033,82.5,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,1234567,82.5,BLACK,ELIGIBLE,0.9\n",
    b"HARVEST,40\n",
    b"HARVEST,41,x\n",
    b"PING,42\n",
    b"PING\n",
    b"PING,\n",
    b"PING,abc\n",
    b"ping,43\n",
    b"FIRE,44\n",
    b"FIRE\n",
    b",\n",
    b"\n",
    b"\r\n",
    b"DISPLAY_TEST,45\r\n",
    b"STATUS,46,UNCALIBRATED\n",
    b"STATUS,47,HAPPY\n",
    b"STATUS,48\n",
    b"A" * 63 + b"\n",
    b"A" * 64 + b"\n",
    b"P" * 200 + b"\nPING,49\n",
    b"PING,50\x00\n",
    b"PING,51\xff\n",
    b"PING,52\x07\n",
    b"a,b,c,d,e,f,g,h,i,j\n",
    b"RESULT,53,82.5,BLACK,ELIGIBLE,0.9,,,,,\n",
    b"HELLO,1\nPING,1\n",  # new session resets the sequence
    b"PING,999990\nPING,5\n",  # wrap-around accepted
    b"PING,500000\nPING,5\n",  # not a wrap: stale
    # Boundaries (added after a mutation test showed these were not covered):
    b"HELLO,1\nPING,850000\nPING,5\n",  # between wrap thresholds: stale
    b"HELLO,1\nPING,900001\nPING,99999\nPING,100000\n",
    b"HELLO,1\nPING,999999\nPING,1\n",
    b"RESULT,60,1000.5,BLACK,ELIGIBLE,0.9\n",
    b"RESULT,61,0,BLACK,REJECT,0\n",
    b"RESULT,62,0.0,BLACK,REJECT,0.0\n",
    b"RESULT,63,.5,BLACK,REJECT,0.5\n",
    b"RESULT,64,5.,BLACK,REJECT,0.5\n",
    b"RESULT,65,05.5,BLACK,REJECT,.5\n",
    b"RESULT,66,82.5,BLACK,REJECT,1.\n",
    b"RESULT,67,82.5,BLACK,REJECT,2\n",
    b"RESULT,68,82.5,BLACK,REJECT,1.001\n",
    b"HELLO,0001\nHELLO,001\nHELLO,01\n",
]


@pytest.mark.parametrize("actuators", [False, True])
def test_corpus_matches_python_mirror(host_binary, actuators):
    data = b"".join(CORPUS)
    fw = run_firmware(host_binary, data, actuators)
    py = run_python(data, actuators)
    assert fw == py
    assert len(fw) > len(CORPUS)  # every non-blank line produced output


def test_lcd_lines_fit_16_columns(host_binary):
    for line in run_firmware(host_binary, b"".join(CORPUS)):
        if line.startswith("INFO,lcd:"):
            l1, l2 = line[len("INFO,lcd:") :].split("|")
            assert len(l1) <= 16 and len(l2) <= 16, line


def test_harvest_is_always_refused(host_binary):
    for actuators in (False, True):
        out = run_firmware(host_binary, b"HELLO,1\nHARVEST,1\nHARVEST,2\n", actuators)
        assert [o for o in out if o.startswith(("ACK", "ERROR"))] == [
            "ERROR,1,ACTUATORS_DISABLED",
            "ERROR,2,ACTUATORS_DISABLED",
        ]


def test_result_never_triggers_harvest(host_binary):
    out = run_firmware(host_binary, b"RESULT,1,95.0,BLACK,ELIGIBLE,0.99\n", actuators=True)
    assert out == ["INFO,lcd:H 95.0 BLACK|ELIGIBLE c0.99", "ACK,1,OK"]


def _mutations(rng: random.Random, n: int) -> list[bytes]:
    alphabet = b"RESULTPINGHARVESTACKOK0123456789.,NA_BLACKELIGIBLE \r\x00\xff-"
    seeds = [line.rstrip(b"\n") for line in CORPUS if line.strip()]
    out = []
    for _ in range(n):
        s = bytearray(rng.choice(seeds))
        for _ in range(rng.randint(1, 4)):
            op = rng.randrange(3)
            pos = rng.randrange(len(s) + 1)
            if op == 0:
                s.insert(pos, rng.choice(alphabet))
            elif op == 1 and s:
                del s[min(pos, len(s) - 1)]
            elif s:
                s[min(pos, len(s) - 1)] = rng.choice(alphabet)
        out.append(bytes(s) + b"\n")
    return out


def test_fuzzed_input_matches_python_mirror(host_binary):
    data = b"".join(_mutations(random.Random(320), 3000))
    assert run_firmware(host_binary, data) == run_python(data)


# ------------------------------------------------ LEDs and servos (added 2026-11-26)

ACTUATOR_CORPUS = [
    b"HELLO,1\n",
    b"LEDS,1,G,R\n",
    b"LEDS,2,OFF,OFF\n",
    b"LEDS,3,B,G\n",
    b"LEDS,4,X,G\n",
    b"LEDS,5,G\n",
    b"LEDS,6,g,r\n",
    b"LEDS,7,G,R,B\n",
    b"SERVO,8,SWING,98,4\n",  # not enabled yet
    b"ENABLE,9,1\n",
    b"ENABLE,10,2\n",
    b"ENABLE,11\n",
    b"SERVO,12,SWING,98,4\n",
    b"SERVO,13,GRIP,172,3\n",
    b"SERVO,13,GRIP,172,3\n",  # duplicate: not applied twice
    b"SERVO,14,SWING,180,0\n",
    b"SERVO,15,SWING,181,4\n",
    b"SERVO,16,GRIP,9,3\n",  # below the gripper's rest angle: allowed since 2026-12-09
    b"SERVO,17,GRIP,10,3\n",
    b"SERVO,18,ARM,90,3\n",
    b"SERVO,19,SWING,90\n",
    b"SERVO,20,SWING,90,100\n",
    b"SERVO,21,SWING,9o,4\n",
    b"SERVO,22,SWING,0090,4\n",
    b"SERVO,23,SWING,0,99\n",
    b"STOP,24\n",
    b"STOP,25,now\n",
    b"ENABLE,26,0\n",
    b"SERVO,27,SWING,98,4\n",  # disabled again
    b"ENABLE,28,1\nHELLO,1\nSERVO,1,SWING,98,4\n",  # a new session disables the servos
]


@pytest.mark.parametrize("actuators", [False, True])
def test_actuator_corpus_matches_python_mirror(host_binary, actuators):
    data = b"".join(ACTUATOR_CORPUS)
    assert run_firmware(host_binary, data, actuators) == run_python(data, actuators)


def _replies(lines):
    return [o for o in lines if o.startswith(("ACK", "ERROR"))]


def test_leds_are_set_without_enabling_anything(host_binary):
    out = run_firmware(host_binary, b"HELLO,1\nLEDS,1,G,R\nLEDS,2,X,R\n")
    assert out[-3:] == ["INFO,leds:G,R", "ACK,1,OK", "ERROR,2,BAD_FIELD"]


def test_servos_are_refused_until_enabled(host_binary):
    out = run_firmware(host_binary, b"HELLO,1\nSERVO,1,SWING,98,4\n", actuators=True)
    assert _replies(out) == ["ERROR,1,ACTUATORS_DISABLED"]
    assert not any("servo:" in o for o in out)


def test_enable_then_move_reports_moving_then_done(host_binary):
    out = run_firmware(host_binary, b"HELLO,1\nENABLE,1,1\nSERVO,2,SWING,98,4\n", actuators=True)
    assert out[-5:] == [
        "INFO,actuators:ON",
        "ACK,1,OK",
        "INFO,servo:SWING,98,MOVING",
        "ACK,2,OK",
        "INFO,servo:SWING,98,DONE",
    ]


def test_firmware_built_without_actuators_cannot_be_enabled(host_binary):
    out = run_firmware(host_binary, b"HELLO,1\nENABLE,1,1\nSERVO,2,GRIP,172,3\n", actuators=False)
    assert _replies(out) == ["ERROR,1,ACTUATORS_DISABLED", "ERROR,2,ACTUATORS_DISABLED"]


def test_angles_outside_the_tested_range_are_rejected(host_binary):
    data = b"HELLO,1\nENABLE,1,1\nSERVO,2,SWING,181,4\nSERVO,3,GRIP,9,3\nSERVO,4,GRIP,0,3\n"
    assert _replies(run_firmware(host_binary, data, actuators=True)) == [
        "ACK,1,OK",
        "ERROR,2,BAD_FIELD",
        "ACK,3,OK",  # the gripper has no lower limit of its own (removed 2026-12-09)
        "ACK,4,OK",
    ]


def test_a_new_session_disables_the_servos(host_binary):
    data = b"HELLO,1\nENABLE,1,1\nHELLO,1\nSERVO,1,SWING,98,4\n"
    assert _replies(run_firmware(host_binary, data, actuators=True))[-1] == (
        "ERROR,1,ACTUATORS_DISABLED"
    )


# ------------------------------------------------ bunching servo on D10 (added 2026-12-02)

BUNCH_CORPUS = [
    b"HELLO,1\n",
    b"SERVO,1,BUNCH,90,3\n",  # not enabled yet
    b"ENABLE,2,1\n",
    b"SERVO,3,BUNCH,90,3\n",
    b"SERVO,4,BUNCH,0,0\n",  # no lower limit, unlike the gripper
    b"SERVO,5,BUNCH,180,3\n",
    b"SERVO,6,BUNCH,181,3\n",
    b"SERVO,7,bunch,90,3\n",
]


@pytest.mark.parametrize("actuators", [False, True])
def test_bunch_corpus_matches_python_mirror(host_binary, actuators):
    data = b"".join(BUNCH_CORPUS)
    assert run_firmware(host_binary, data, actuators) == run_python(data, actuators)


def test_bunch_servo_moves_over_its_full_range(host_binary):
    out = run_firmware(host_binary, b"".join(BUNCH_CORPUS), actuators=True)
    assert _replies(out) == [
        "ERROR,1,ACTUATORS_DISABLED",
        "ACK,2,OK",
        "ACK,3,OK",
        "ACK,4,OK",
        "ACK,5,OK",
        "ERROR,6,BAD_FIELD",
        "ERROR,7,BAD_FIELD",
    ]
    assert "INFO,servo:BUNCH,90,MOVING" in out


def test_result_still_never_moves_anything_when_enabled(host_binary):
    data = b"HELLO,1\nENABLE,1,1\nRESULT,2,95.0,BLACK,ELIGIBLE,0.99\n"
    out = run_firmware(host_binary, data, actuators=True)
    assert not any("servo:" in o for o in out)


def test_fuzzed_actuator_input_matches_python_mirror(host_binary):
    rng = random.Random(321)
    alphabet = b"LEDSERVOENABLESTOPSWINGGRIPRGBOFF0123456789, \r\x00\xff-"
    seeds = [line.rstrip(b"\n") for line in ACTUATOR_CORPUS if b"\n" not in line.rstrip(b"\n")]
    lines = []
    for _ in range(3000):
        s = bytearray(rng.choice(seeds))
        for _ in range(rng.randint(0, 3)):
            pos = rng.randrange(len(s) + 1)
            op = rng.randrange(3)
            if op == 0:
                s.insert(pos, rng.choice(alphabet))
            elif op == 1 and s:
                del s[min(pos, len(s) - 1)]
            elif s:
                s[min(pos, len(s) - 1)] = rng.choice(alphabet)
        lines.append(bytes(s) + b"\n")
    data = b"".join(lines)
    for actuators in (False, True):
        assert run_firmware(host_binary, data, actuators) == run_python(data, actuators)


# ------------------------------------------------ HOLD: power one servo (added 2026-12-09)

HOLD_CORPUS = [
    b"HELLO,1\n",
    b"HOLD,1,BUNCH,40\n",
    b"SERVO,2,BUNCH,45,3\n",
    b"SERVO,3,SWING,98,4\n",  # the swing is still limp
    b"HOLD,4,BUNCH,90\n",  # already powered: would jump
    b"HOLD,5,GRIP,9\n",  # below the gripper's rest angle: allowed
    b"HOLD,6,GRIP,10\n",
    b"HOLD,7,SWING,181\n",
    b"HOLD,8,ARM,90\n",
    b"HOLD,9,SWING\n",
    b"HOLD,10,SWING,90,3\n",
    b"HOLD,11,SWING,090\n",
    b"ENABLE,12,1\n",  # powers the rest (the swing) at rest
    b"SERVO,13,SWING,98,4\n",
    b"HOLD,14,SWING,90\n",
    b"ENABLE,15,0\n",
    b"SERVO,16,BUNCH,45,3\n",  # limp again
    b"HOLD,17,BUNCH,45\n",
    b"HOLD,17,BUNCH,45\n",  # duplicate
    b"HOLD,18,SWING,20\nHELLO,1\nSERVO,1,SWING,25,4\n",  # a new session lets go
]


@pytest.mark.parametrize("actuators", [False, True])
def test_hold_corpus_matches_python_mirror(host_binary, actuators):
    data = b"".join(HOLD_CORPUS)
    assert run_firmware(host_binary, data, actuators) == run_python(data, actuators)


def test_hold_powers_one_servo_where_it_is_and_leaves_the_others_limp(host_binary):
    data = b"HELLO,1\nHOLD,1,BUNCH,40\nSERVO,2,BUNCH,41,3\nSERVO,3,SWING,5,4\nHOLD,4,BUNCH,90\n"
    out = run_firmware(host_binary, data, actuators=True)
    assert out[-7:] == [
        "INFO,servo:BUNCH,40,HELD",
        "ACK,1,OK",
        "INFO,servo:BUNCH,41,MOVING",
        "ACK,2,OK",
        "INFO,servo:BUNCH,41,DONE",
        "ERROR,3,ACTUATORS_DISABLED",
        "ERROR,4,ALREADY_ON",
    ]


def test_hold_is_refused_without_actuators(host_binary):
    out = run_firmware(host_binary, b"HELLO,1\nHOLD,1,BUNCH,40\n", actuators=False)
    assert _replies(out) == ["ERROR,1,ACTUATORS_DISABLED"]
