import csv

from me320_sensing.config import AppSettings
from me320_sensing.storage import (
    append_csv,
    load_json,
    save_json,
    settings_from_dict,
    settings_to_dict,
)


def test_settings_round_trip(tmp_path):
    s = AppSettings()
    s.detection.junction_band_mm = 1.5
    s.color.require_backdrop_reference = False
    s.serial.port = "/dev/cu.usbmodem1101"
    save_json(tmp_path / "settings.json", settings_to_dict(s))
    loaded = settings_from_dict(AppSettings, load_json(tmp_path / "settings.json"))
    assert loaded == s


def test_settings_tolerate_unknown_missing_and_mistyped_fields():
    data = {
        "detection": {"junction_band_mm": 3, "burst_frames": "five", "removed_option": 1},
        "color": {"black_max_delta_l": None, "require_backdrop_reference": 1},
        "decision": "not a dict",
        "future_section": {"x": 1},
    }
    s = settings_from_dict(AppSettings, data)
    default = AppSettings()
    assert s.detection.junction_band_mm == 3.0 and isinstance(s.detection.junction_band_mm, float)
    assert s.detection.burst_frames == default.detection.burst_frames
    assert s.color.black_max_delta_l == default.color.black_max_delta_l  # null ignored
    assert s.color.require_backdrop_reference is True  # 1 is not a bool: default kept
    assert s.decision == default.decision


def test_append_csv_writes_header_once(tmp_path):
    path = tmp_path / "logs" / "d.csv"
    append_csv(path, {"a": 1, "b": "x, y"})
    append_csv(path, {"a": 2, "b": "z"})
    rows = list(csv.DictReader(path.open()))
    assert rows == [{"a": "1", "b": "x, y"}, {"a": "2", "b": "z"}]
