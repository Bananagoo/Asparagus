"""Command-line entrypoint: `uv run me320-sensing [--demo]`."""

from __future__ import annotations

import argparse

from me320_sensing import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="me320-sensing", description="ME-320 Sensing Lab")
    parser.add_argument("--demo", action="store_true", help="run with SIMULATED synthetic frames")
    parser.add_argument("--camera", type=int, default=None, help="camera index (AVFoundation)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    # The GUI is wired in a later chunk.
    print("ME-320 Sensing Lab: GUI not implemented yet (scaffolding only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
