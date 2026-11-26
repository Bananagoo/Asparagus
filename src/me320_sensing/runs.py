"""A timed run: Start, judge and pick several spears, Stop.

Every spear judged while the run is active becomes one record. The run folder gets
`run.json` (rewritten after every spear, so nothing is lost if the app dies) and
`spears.csv` (one row per spear, for a spreadsheet).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from me320_sensing.storage import append_csv, save_json


@dataclass(frozen=True)
class SpearRecord:
    number: int
    t_s: float  # seconds since the run started, when this spear was finished
    clock_time: str
    height_mm: float | None
    uncertainty_mm: float | None
    colour: str
    colour_conf: float
    height_ok: bool
    color_ok: bool
    outcome: str  # "harvested", "rejected", "no spear", "valid, not picked", "pick failed"
    pick_s: float | None  # how long the arm took, when it picked


def format_elapsed(seconds: float) -> str:
    tenths = round(seconds * 10)
    return f"{tenths // 600:02d}:{tenths % 600 // 10:02d}.{tenths % 10}"


class RunSession:
    def __init__(
        self,
        folder: str | Path,
        clock: Callable[[], float] = time.monotonic,
        simulated: bool = False,
    ) -> None:
        self.folder = Path(folder)
        self.simulated = simulated
        self.records: list[SpearRecord] = []
        self.started_at = ""
        self._clock = clock
        self._t0: float | None = None
        self._duration: float | None = None

    @property
    def active(self) -> bool:
        return self._t0 is not None and self._duration is None

    @property
    def elapsed_s(self) -> float:
        if self._t0 is None:
            return 0.0
        return self._duration if self._duration is not None else self._clock() - self._t0

    @property
    def harvested(self) -> int:
        return sum(r.outcome == "harvested" for r in self.records)

    def start(self) -> None:
        if self._t0 is not None:
            raise RuntimeError("this run was already started")
        self._t0 = self._clock()
        self.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save()

    def add(
        self,
        *,
        height_mm: float | None,
        uncertainty_mm: float | None,
        colour: str,
        colour_conf: float,
        height_ok: bool,
        color_ok: bool,
        outcome: str,
        pick_s: float | None = None,
    ) -> SpearRecord:
        def rounded(value: float | None, digits: int) -> float | None:
            return None if value is None else round(float(value), digits)

        record = SpearRecord(
            number=len(self.records) + 1,
            t_s=round(self.elapsed_s, 2),
            clock_time=time.strftime("%H:%M:%S"),
            height_mm=rounded(height_mm, 2),
            uncertainty_mm=rounded(uncertainty_mm, 2),
            colour=str(colour),
            colour_conf=round(float(colour_conf), 2),
            height_ok=height_ok,
            color_ok=color_ok,
            outcome=outcome,
            pick_s=rounded(pick_s, 2),
        )
        self.records.append(record)
        append_csv(self.folder / "spears.csv", asdict(record))
        self._save()
        return record

    def stop(self) -> None:
        if self.active:
            self._duration = self._clock() - self._t0
            self._save()

    def _save(self) -> None:
        save_json(
            self.folder / "run.json",
            {
                "started_at": self.started_at,
                "simulated": self.simulated,
                "finished": not self.active,
                "duration_s": round(self.elapsed_s, 2),
                "harvested": self.harvested,
                "spears": [asdict(r) for r in self.records],
            },
        )
