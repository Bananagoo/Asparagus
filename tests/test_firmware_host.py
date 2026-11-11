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
