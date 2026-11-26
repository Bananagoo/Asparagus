"""Command-line entrypoint: `uv run me320-sensing [--demo]` opens the GUI; other flags are tools."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from me320_sensing import __version__
from me320_sensing.config import CameraSettings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="me320-sensing", description="ME-320 Sensing Lab")
    parser.add_argument("--demo", action="store_true", help="run with SIMULATED synthetic frames")
    parser.add_argument(
        "--camera", type=int, default=None, help="camera index (default: saved setting, else 0)"
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=None,
        help="rotate every camera frame clockwise by this many degrees (default: saved setting)",
    )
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
    parser.add_argument(
        "--analyze-demo",
        nargs="?",
        const="",
        metavar="DIR",
        help="run detection on all SIMULATED scenes; optionally save overlays to DIR",
    )
    parser.add_argument(
        "--calibrate-image",
        metavar="FILE",
        help="check board calibration on a saved photo; writes *_calibration.png overlays",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def probe_camera(
    index: int, seconds: float = 3.0, save: str | None = None, rotate_deg: int = 0
) -> int:
    """`seconds` of warm-up also lets auto-exposure settle before the burst."""
    import cv2

    from me320_sensing.camera import CameraError, FrameGrabber, OpenCVCamera

    grabber = FrameGrabber(OpenCVCamera(CameraSettings(index=index, rotate_deg=rotate_deg)))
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


def calibrate_image(file: str) -> int:
    """Report board calibration quality for one photo (does not save calibration)."""
    import cv2

    from me320_sensing.calibration import calibrate_board, draw_calibration_overlay, rectify_board
    from me320_sensing.camera import CameraError, load_image

    try:
        image = load_image(file)
    except CameraError as exc:
        print(f"ERROR: {exc}")
        return 1
    cal = calibrate_board(image)
    print(f"Image: {cal.image_width}x{cal.image_height}")
    print(f"Markers found: {sorted(cal.marker_corners_px)}")
    if cal.reprojection_rms_px is not None:
        print(
            f"Reprojection: RMS {cal.reprojection_rms_px:.2f} px "
            f"(~{cal.reprojection_rms_mm:.2f} mm), worst {cal.reprojection_max_px:.2f} px"
        )
        print(f"Scale at spear zone: {cal.px_per_mm_at_spear:.2f} px/mm")
    for w in cal.warnings:
        print(f"WARNING: {w}")
    for p in cal.problems:
        print(f"PROBLEM: {p}")
    print("CALIBRATION VALID" if cal.valid else "CALIBRATION INVALID")
    stem = Path(file).with_suffix("")
    cv2.imwrite(f"{stem}_calibration.png", draw_calibration_overlay(image, cal))
    print(f"Overlay: {stem}_calibration.png")
    view = rectify_board(image, cal)
    if view is not None:
        cv2.imwrite(f"{stem}_rectified.png", view)
        print(f"Rectified board: {stem}_rectified.png")
    return 0 if cal.valid else 2


def analyze_demo(directory: str) -> int:
    import cv2

    from me320_sensing.demo import DEMO_SCENES, demo_calibration, render
    from me320_sensing.detection import analyze_burst, draw_detection_overlay

    cal = demo_calibration()
    out = Path(directory) if directory else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    print("SIMULATED frames - shows the pipeline works, NOT real-world accuracy\n")
    print(f"{'scene':18} {'true':>6} {'measured':>15} {'base':>15} {'colour':>9} {'decision':>9}")
    for name, scene in DEMO_SCENES.items():
        if scene.board or scene.empty:
            continue
        frames = [render(scene, i) for i in range(5)]
        a = analyze_burst(frames, cal)
        h = a.height
        measured = f"{h.height_mm:.1f} ± {h.uncertainty_mm:.1f}" if h else "--"
        print(
            f"{name:18} {scene.height_mm:6.1f} {measured:>15} {a.base_source or '--':>15} "
            f"{a.color.color:>9} {a.decision.decision:>9}   "
            f"({a.timings_ms.get('total', 0):.0f} ms)  {a.decision.reasons[0]}"
        )
        if out:
            cv2.imwrite(str(out / f"detect_{name}.png"), draw_detection_overlay(frames[-1], a, cal))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.analyze_demo is not None:
        return analyze_demo(args.analyze_demo)
    if args.calibrate_image:
        return calibrate_image(args.calibrate_image)
    if args.probe_camera:
        return probe_camera(args.camera or 0, save=args.save, rotate_deg=args.rotate or 0)
    if args.export_demo:
        return export_demo(args.export_demo)
    from me320_sensing.ui import run_gui

    return run_gui(demo_mode=args.demo, camera_index=args.camera, rotate_deg=args.rotate)


if __name__ == "__main__":
    raise SystemExit(main())
