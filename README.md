# ME-320 Sensing Lab (V1)

> **Status: work in progress — scaffolding only.** The full README (hardware, calibration,
> operator workflow, decision policy, serial protocol, limitations) is written in a later chunk.

Laptop + Arduino Uno sensing software for the ME-320 asparagus harvester. The authoritative
requirements are in [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md). The team's calibration
sheet is [`docs/calibration/ME320_Calibration_Board_A4.pdf`](docs/calibration/ME320_Calibration_Board_A4.pdf)
(moved unchanged from the repo root; SHA-256 `f4afc767…936fe9`).

## Quick start (macOS, Apple M1)

```bash
# install uv once: https://docs.astral.sh/uv/getting-started/installation/
curl -LsSf https://astral.sh/uv/install.sh | sh

uv sync                          # creates .venv with Python 3.12 + locked deps
uv run me320-sensing --demo      # (GUI arrives in a later chunk)
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
