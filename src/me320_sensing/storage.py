"""Small file helpers: JSON settings/calibration (CSV logs and snapshots come later)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


class StorageError(RuntimeError):
    pass


def save_json(path: str | Path, data: dict[str, Any]) -> Path:
    """Write JSON atomically: a crash mid-write never leaves a half-written file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return p


def load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise StorageError(f"File not found: {p}") from exc
    except json.JSONDecodeError as exc:
        raise StorageError(f"Not valid JSON: {p} ({exc})") from exc
    if not isinstance(data, dict):
        raise StorageError(f"Expected a JSON object in {p}")
    return data


# ------------------------------------------------------------ settings


def settings_to_dict(settings: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(settings)


def settings_from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Build a (nested) settings dataclass, keeping defaults for missing or
    mistyped fields and ignoring unknown keys (older/newer settings files)."""
    from dataclasses import fields, is_dataclass

    instance = cls()
    for f in fields(cls):
        if f.name not in data:
            continue
        current, value = getattr(instance, f.name), data[f.name]
        if is_dataclass(current):
            if isinstance(value, dict):
                setattr(instance, f.name, settings_from_dict(type(current), value))
        elif current is None:  # optional field (e.g. serial port): accept str or None
            if value is None or isinstance(value, str):
                setattr(instance, f.name, value)
        elif value is None:
            continue
        elif isinstance(current, bool):
            if isinstance(value, bool):
                setattr(instance, f.name, value)
        elif isinstance(current, int | float) and isinstance(value, int | float):
            if not isinstance(value, bool):
                setattr(instance, f.name, type(current)(value))
        elif isinstance(value, type(current)):
            setattr(instance, f.name, value)
    return instance


# ------------------------------------------------------------ CSV log


def append_csv(path: str | Path, row: dict[str, Any]) -> Path:
    """Append one row; writes the header when the file is new."""
    import csv

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists() or p.stat().st_size == 0
    with p.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
    return p
