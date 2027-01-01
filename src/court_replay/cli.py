"""Unified CLI for court-replay (demo, import, calibrate, extract, view, stats, render)."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

from .export import render_video
from .importers import import_sportvu_json, import_tracking_table
from .renderer import RenderOptions
from .stats import summary
from .synthetic import synthetic_clip
from .tracking import load_clip, save_clip
from .viewer import run_viewer


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _size(value: str) -> tuple[int, int]:
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", value):
        raise ValueError("size must be WIDTHxHEIGHT with positive even dimensions")
    width, height = map(int, value.split("x"))
    if width % 2 or height % 2:
        raise ValueError("size must have even dimensions")
    return width, height


def _parser() -> _Parser:
    parser = _Parser(
        prog="court-replay",
        description="Replay and analyse basketball tracking data (NBA & FIBA)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="generate offline 5v5 basketball demo clip")
    demo.add_argument("--offline", action="store_true")
    demo.add_argument("--no-view", action="store_true")
    demo.add_argument("--league", choices=("nba", "fiba"), default="nba")
    demo.add_argument("-o", type=Path, default=Path("build/demo"))

    web = sub.add_parser("web", help="launch the interactive web UI dashboard on localhost")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)

    imp = sub.add_parser("import", help="import CSV/Parquet/JSON or SportVU tracking")
    imp.add_argument("source", type=Path)
    imp.add_argument("--format", choices=("table", "sportvu"), default="table")
    imp.add_argument("--league", choices=("nba", "fiba"), default="nba")
    imp.add_argument("--fps", type=float, default=25.0)
    imp.add_argument("--units", choices=("m", "ft"), default="m")
    imp.add_argument("--origin", choices=("centre", "corner"), default="centre")
    imp.add_argument("--event-index", type=int, default=0)
    imp.add_argument("--home-attacks", choices=("left", "right"))
    imp.add_argument("-o", type=Path, required=True)

    for command in ("view", "stats", "render"):
        p = sub.add_parser(command)
        p.add_argument("folder", type=Path)
        if command in ("view", "render"):
            p.add_argument("--control", action="store_true")
            p.add_argument("--lines", action="store_true")
            p.add_argument("--pressure", action="store_true")
            p.add_argument("--trails", action="store_true")
            p.add_argument("--shape", action="store_true")
            p.add_argument("--heatmap", choices=("home", "away", "selected"))
            p.add_argument("--labels", choices=("id", "speed", "off"), default="id")
            p.add_argument("--no-labels", dest="labels", action="store_const", const="off")
        if command == "render":
            p.add_argument("-o", type=Path, required=True)
            p.add_argument("--size")
            p.add_argument("--side-by-side", action="store_true")
            p.add_argument("--video", type=Path)
            p.add_argument("--start", type=float, default=0.0)
            p.add_argument("--end", type=float)
            p.add_argument("--no-hud", action="store_true")

    for command in ("calibrate", "extract"):
        p = sub.add_parser(command)
        p.add_argument("video", type=Path)
        p.add_argument("-o", type=Path, required=True)
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--end", type=float)
        p.add_argument("--league", choices=("nba", "fiba"), default="nba")
        if command == "calibrate":
            p.add_argument("--every", type=float, default=2.5)
        else:
            p.add_argument("--calibration", type=Path, required=True)
            p.add_argument("--detector", choices=("rfdetr", "ultralytics"), default="rfdetr")
            p.add_argument("--detector-weights", type=Path)
            p.add_argument("--model-size", default="nano")
            p.add_argument("--resolution", type=int, default=768)
            p.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
            p.add_argument("--no-cache", action="store_true")
            p.add_argument("--home-attacks", choices=("left", "right"))
    return parser


def _extract_command(args):
    if not args.video.is_file():
        raise ValueError(f"Unreadable video: {args.video}")
    from .extract import require_extract

    require_extract()
    from .extract.video import VideoReader

    with VideoReader(args.video, args.start, args.end) as reader:
        if args.command == "calibrate":
            from .extract.calibrate_ui import _run_calibrate

            _run_calibrate(reader, args.o, args.every, league=args.league)
            return
        fps = reader.info.fps

    from .extract.calibration import KeyframeFlowMapper, load_calibration
    from .extract.detect import RFDetrDetector, UltralyticsDetector
    from .extract.pipeline import ExtractConfig, run_extract

    mapper = KeyframeFlowMapper(load_calibration(args.calibration))
    if not math.isclose(mapper.calibration.fps, fps, rel_tol=0.001):
        raise ValueError(
            f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
        )
    if args.detector == "ultralytics":
        if args.detector_weights is None:
            raise ValueError("--detector-weights required for ultralytics")
        detector = UltralyticsDetector(args.detector_weights, args.device)
    else:
        detector = RFDetrDetector(
            args.model_size, args.resolution, args.device, weights=args.detector_weights
        )
    cfg = ExtractConfig(
        start_s=args.start,
        end_s=args.end,
        device=args.device,
        detector=detector,
        mapper=mapper,
        home_attacks=args.home_attacks,
        league=args.league,
    )

    def progress(stage, i, n):
        print(f"{stage}: {i}/{n}", flush=True)

    if args.no_cache:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="court-replay-") as temp:
            cfg.cache_dir = Path(temp)
            run_extract(args.video, args.o, cfg, progress)
    else:
        run_extract(args.video, args.o, cfg, progress)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "demo":
            clip = synthetic_clip(league=args.league)
            save_clip(clip, args.o)
            if not args.no_view:
                run_viewer(clip)
        elif args.command == "web":
            import uvicorn

            uvicorn.run("court_replay.web:app", host=args.host, port=args.port, reload=False)
        elif args.command == "import":
            if args.format == "sportvu":
                clip = import_sportvu_json(
                    args.source,
                    event_index=args.event_index,
                    fps=args.fps,
                    league=args.league,
                    home_attacks=args.home_attacks,
                )
            else:
                clip = import_tracking_table(
                    args.source,
                    league=args.league,
                    fps=args.fps,
                    units=args.units,
                    origin=args.origin,
                    home_attacks=args.home_attacks,
                )
            save_clip(clip, args.o)
        elif args.command in ("calibrate", "extract"):
            _extract_command(args)
        else:
            clip = load_clip(args.folder)
            if args.command == "view":
                run_viewer(
                    clip,
                    RenderOptions(
                        control=args.control,
                        lines=args.lines,
                        pressure=args.pressure,
                        trails=args.trails,
                        shape=args.shape,
                        heatmap=args.heatmap,
                        labels=args.labels,
                    ),
                )
            elif args.command == "stats":
                result = summary(clip)
                print(json.dumps(result, indent=2, allow_nan=False))
            else:
                dimensions = _size(
                    args.size or ("3840x1080" if args.side_by_side else "1920x1080")
                )
                opts = RenderOptions(
                    width=dimensions[0],
                    height=dimensions[1],
                    trails=args.trails,
                    shape=args.shape,
                    heatmap=args.heatmap,
                    hud=not args.no_hud,
                    labels=args.labels,
                    control=args.control,
                    lines=args.lines,
                    pressure=args.pressure,
                )
                render_video(
                    clip,
                    args.o,
                    opts,
                    args.start,
                    args.end,
                    side_by_side=args.side_by_side,
                    video=args.video,
                )
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"court-replay: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main())
