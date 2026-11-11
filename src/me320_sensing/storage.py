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
