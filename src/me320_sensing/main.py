"""Command-line entrypoint: `uv run me320-sensing [--demo | --probe-camera | --export-demo DIR]`."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from me320_sensing import __version__
from me320_sensing.config import CameraSettings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="me320-sensing", description="ME-320 Sensing Lab")
    parser.add_argument("--demo", action="store_true", help="run with SIMULATED synthetic frames")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument(
        "--probe-camera",
        action="store_true",
        help="open the camera, report resolution / open time / measured FPS, then exit",
    )
    parser.add_argument(
        "--save", metavar="FILE", help="with --probe-camera: save one captured frame (e.g. .png)"
    )
    parser.add_argument(
        "--export-demo", metavar="DIR", help="write SIMULATED demo frames as PNGs, then exit"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def probe_camera(index: int, seconds: float = 3.0, save: str | None = None) -> int:
    """`seconds` of warm-up also lets auto-exposure settle before the burst."""
    import cv2

    from me320_sensing.camera import CameraError, FrameGrabber, OpenCVCamera

    grabber = FrameGrabber(OpenCVCamera(CameraSettings(index=index)))
    try:
        info = grabber.start()
    except CameraError as exc:
        print(f"ERROR: {exc}")
        return 1
    try:
        print(f"Opened {info.name} in {info.open_seconds:.2f} s")
        print(f"Resolution: {info.width}x{info.height}, driver-reported FPS: {info.fps_reported}")
        for w in info.warnings:
            print(f"WARNING: {w}")
        time.sleep(seconds)
        t0 = time.monotonic()
        frames = grabber.burst(5)
        print(f"Measured FPS over last ~1 s: {grabber.fps_measured:.1f}")
        print(f"5-frame burst after request: {time.monotonic() - t0:.3f} s")
        print(f"Frames are fresh: {all(f.timestamp >= t0 for f in frames)}")
        if save:
            path = Path(save)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), frames[-1].image):
                print(f"ERROR: could not write {path} (use a .png or .jpg name)")
                return 1
            print(f"Saved frame to {path.resolve()}")
    except CameraError as exc:
        print(f"ERROR: {exc}")
        return 1
    finally:
        grabber.stop()
    return 0


def export_demo(directory: str) -> int:
    import cv2

    from me320_sensing.demo import DEMO_SCENES, render

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, scene in DEMO_SCENES.items():
        path = out / f"sim_{name}.png"
        cv2.imwrite(str(path), render(scene))
        print(f"{path}  {scene.description}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.probe_camera:
        return probe_camera(args.camera, save=args.save)
    if args.export_demo:
        return export_demo(args.export_demo)
    # The GUI is wired in a later chunk.
    print("ME-320 Sensing Lab: GUI not implemented yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
