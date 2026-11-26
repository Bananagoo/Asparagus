"""Timed runs: pure logic with a fake clock, files in a temp folder."""

import csv
import json

import pytest

from me320_sensing.runs import RunSession, format_elapsed


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def started(tmp_path, clock=None) -> RunSession:
    run = RunSession(tmp_path / "run_test", clock=clock or FakeClock())
    run.start()
    return run


def test_timer_runs_from_start_to_stop_and_then_freezes(tmp_path):
    clock = FakeClock()
    run = RunSession(tmp_path / "r", clock=clock)
    assert not run.active and run.elapsed_s == 0.0
    run.start()
    clock.now += 12.5
    assert run.active and run.elapsed_s == pytest.approx(12.5)
    run.stop()
    clock.now += 60
    assert not run.active and run.elapsed_s == pytest.approx(12.5)


def test_each_spear_is_numbered_and_stamped_with_the_run_time(tmp_path):
    clock = FakeClock()
    run = started(tmp_path, clock)
    clock.now += 4.0
    first = run.add(
        height_mm=96.3,
        uncertainty_mm=2.6,
        colour="BLACK",
        colour_conf=0.9,
        height_ok=True,
        color_ok=True,
        outcome="harvested",
        pick_s=3.1,
    )
    clock.now += 5.0
    second = run.add(
        height_mm=71.0,
        uncertainty_mm=1.0,
        colour="BLACK",
        colour_conf=0.9,
        height_ok=False,
        color_ok=True,
        outcome="rejected",
    )
    assert (first.number, second.number) == (1, 2)
    assert first.t_s == pytest.approx(4.0) and second.t_s == pytest.approx(9.0)
    assert run.harvested == 1


def test_three_harvested_spears_are_saved_as_json_and_csv(tmp_path):
    clock = FakeClock()
    run = started(tmp_path, clock)
    for height in (96.3, 88.0, 101.5):
        clock.now += 6.0
        run.add(
            height_mm=height,
            uncertainty_mm=2.0,
            colour="BLACK",
            colour_conf=0.8,
            height_ok=True,
            color_ok=True,
            outcome="harvested",
            pick_s=3.0,
        )
    clock.now += 1.0
    run.stop()

    data = json.loads((run.folder / "run.json").read_text())
    assert data["duration_s"] == pytest.approx(19.0)
    assert data["harvested"] == 3 and data["finished"] is True
    assert [s["height_mm"] for s in data["spears"]] == [96.3, 88.0, 101.5]
    assert [s["t_s"] for s in data["spears"]] == pytest.approx([6.0, 12.0, 18.0])

    rows = list(csv.DictReader((run.folder / "spears.csv").open()))
    assert [r["number"] for r in rows] == ["1", "2", "3"]
    assert rows[0]["colour"] == "BLACK" and rows[0]["outcome"] == "harvested"


def test_a_spear_is_on_disk_before_the_run_is_stopped(tmp_path):
    run = started(tmp_path)
    run.add(
        height_mm=90.0,
        uncertainty_mm=1.0,
        colour="BLACK",
        colour_conf=0.8,
        height_ok=True,
        color_ok=True,
        outcome="harvested",
        pick_s=3.0,
    )
    data = json.loads((run.folder / "run.json").read_text())  # crash-safe: already saved
    assert data["finished"] is False and len(data["spears"]) == 1


def test_no_spear_found_is_recorded_without_a_height(tmp_path):
    run = started(tmp_path)
    rec = run.add(
        height_mm=None,
        uncertainty_mm=None,
        colour="UNKNOWN",
        colour_conf=0.0,
        height_ok=False,
        color_ok=False,
        outcome="no spear",
    )
    assert rec.height_mm is None and run.harvested == 0


def test_a_run_cannot_be_started_twice(tmp_path):
    run = started(tmp_path)
    with pytest.raises(RuntimeError):
        run.start()


def test_elapsed_time_format():
    assert format_elapsed(0) == "00:00.0"
    assert format_elapsed(7.26) == "00:07.3"
    assert format_elapsed(125.0) == "02:05.0"
