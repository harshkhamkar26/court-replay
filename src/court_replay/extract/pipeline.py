"""Extraction orchestration; only the validated Clip contract crosses into viewer."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pandas as pd

from ..tracking import Clip, FRAME_COLUMNS, GameMeta, Segment, TeamMeta, save_clip
from .ball import select_ball
from .calibration import (
    Calibration,
    CourtMapper,
    FrameMapping,
    Keyframe,
    KeyframeFlowMapper,
)
from .cleanup import clean_tracks, stitch_tracks
from .court_model import get_court_spec
from .detect import Detector, RFDetrDetector
from .homography import CalibrationError, project, visible_polygon
from .shots import find_segments
from .teams import assign_roles, track_colours
from .track import track_people
from .video import VideoReader


@dataclass
class ExtractConfig:
    start_s: float = 0.0
    end_s: float | None = None
    device: str = "auto"
    detector: Detector | None = None
    mapper: CourtMapper | None = None
    cache_dir: Path | None = None
    home_attacks: str | None = None
    league: str = "nba"


def _settings(value):
    if isinstance(value, pd.DataFrame):
        return {
            "columns": list(value),
            "hash": sha256(
                pd.util.hash_pandas_object(value, index=True).values.tobytes()
            ).hexdigest(),
        }
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        if value.is_file():
            st = value.stat()
            return {"path": str(value.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        return str(value)
    if is_dataclass(value):
        return _settings(asdict(value))
    if isinstance(value, dict):
        return {str(k): _settings(v) for k, v in value.items() if not callable(v)}
    if isinstance(value, (tuple, list)):
        return [_settings(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {
        "type": type(value).__module__ + "." + type(value).__qualname__,
        "settings": {
            k: _settings(v)
            for k, v in vars(value).items()
            if not k.startswith("_")
            and not callable(v)
            and k != "model"
            and not (k == "boxes" and isinstance(value, KeyframeFlowMapper))
        },
    }


def _key(*parts) -> str:
    return sha256(json.dumps(_settings(parts), sort_keys=True).encode()).hexdigest()[:32]


def mapping_segments(mappings: list[FrameMapping], shots: list[Segment]) -> list[Segment]:
    result = []
    for s in shots:
        start = s.start_frame
        previous = bool(s.usable and mappings[start].usable)
        for f in range(start + 1, s.end_frame + 1):
            usable = bool(s.usable and mappings[f].usable)
            if usable != previous:
                result.append(
                    Segment(
                        start,
                        f - 1,
                        previous,
                        None if previous else "shot" if not s.usable else "mapping",
                    )
                )
                start = f
                previous = usable
        result.append(
            Segment(
                start,
                s.end_frame,
                previous,
                None if previous else "shot" if not s.usable else "mapping",
            )
        )
    return result


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".parquet")
    try:
        df.to_parquet(name, index=False)
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def run_extract(
    video: Path,
    out_dir: Path,
    config: ExtractConfig,
    progress: Callable[[str, int, int], None] | None = None,
) -> Clip:
    if config.mapper is None:
        raise CalibrationError("calibration is required")
    spec = get_court_spec(config.league)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(config.cache_dir) if config.cache_dir is not None else out_dir / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    timings = {}

    with VideoReader(video, config.start_s, config.end_s) as reader:
        n, fps = reader.info.n_frames, reader.info.fps
        mapper = config.mapper
        if isinstance(mapper, KeyframeFlowMapper) and not np.isclose(
            fps, mapper.calibration.fps, rtol=0.001
        ):
            raise CalibrationError(
                f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
            )

        def stage(name, fn):
            if progress:
                progress(name, 0, n)
            t0 = time.perf_counter()
            res = fn()
            timings[name] = time.perf_counter() - t0
            if progress:
                progress(f"{name} ({timings[name]:.3f}s)", n, n)
            return res

        st = Path(video).stat()
        source = {
            "path": str(Path(video).resolve()),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "window": [reader.first, n],
            "fps": fps,
        }
        shots = stage("segments", lambda: find_segments(reader))
        detector = (
            config.detector if config.detector is not None else RFDetrDetector(device=config.device)
        )
        det_path = cache / f"detections-{_key(source, detector, shots)}.parquet"

        def detections():
            if det_path.exists():
                return pd.read_parquet(det_path)
            frames = (
                (f, reader.read(f))
                for s in shots
                if s.usable
                for f in range(s.start_frame, s.end_frame + 1)
            )
            df = detector.detect(frames)
            _atomic_parquet(df, det_path)
            return df

        dets = stage("detections", detections)
        tracks = stage("people tracks", lambda: track_people(dets, fps, shots))
        if isinstance(mapper, KeyframeFlowMapper):
            mapper.boxes = tracks
        mappings = stage("court mapping", lambda: mapper.map_frames(reader, shots))
        if len(mappings) != n:
            raise CalibrationError("court mapper returned wrong frame count")
        for sid, s in enumerate(shots):
            for f in range(s.start_frame, s.end_frame + 1):
                mappings[f].segment_id = sid
                if not s.usable or mappings[f].H is None:
                    mappings[f] = FrameMapping(None, float("inf"), False, sid)

        length = getattr(getattr(mapper, "calibration", None), "court_length", spec.court_length)
        width = getattr(getattr(mapper, "calibration", None), "court_width", spec.court_width)
        view_rows = []
        for f, m in enumerate(mappings):
            if not m.usable:
                continue
            poly = visible_polygon(m.H, reader.info.width, reader.info.height, length, width)
            if poly is not None:
                view_rows.append((f, poly.astype("float32").ravel()))
        view = pd.DataFrame(view_rows, columns=["frame", "polygon"]).astype({"frame": "int32"})
        known = set(view.frame)
        mappings = [
            m if not m.usable or f in known else FrameMapping(None, float("inf"), False, m.segment_id)
            for f, m in enumerate(mappings)
        ]
        segments = mapping_segments(mappings, shots)
        sid_by_frame = {
            f: i for i, s in enumerate(segments) if s.usable for f in range(s.start_frame, s.end_frame + 1)
        }

        rows = []
        for f, g in tracks.groupby("frame"):
            if f not in sid_by_frame:
                continue
            xy = project(mappings[f].H, np.column_stack(((g.x1 + g.x2) / 2, g.y2)))
            for r, (x, y) in zip(g.itertuples(), xy):
                if np.isfinite([x, y]).all():
                    rows.append((int(f), int(r.track_id), x, y, r.confidence, r.cls, sid_by_frame[f], int(r.track_id)))
        pos = pd.DataFrame(
            rows,
            columns=["frame", "track_id", "x", "y", "confidence", "cls", "segment_id", "original_track_id"],
        )
        if not pos.empty:
            keys = list(zip(pos.track_id, pos.segment_id))
            ids = {k: i + 1 for i, k in enumerate(dict.fromkeys(keys))}
            pos["track_id"] = [ids[k] for k in keys]
        pos["t"] = pos.frame / fps

        sampled = stage("torso colours", lambda: track_colours(tracks, reader))
        links = pos[["track_id", "original_track_id"]].drop_duplicates()
        colour_df = links.merge(
            sampled, left_on="original_track_id", right_on="track_id", suffixes=("", "_image")
        )
        roles, colours = stage(
            "roles", lambda: assign_roles(colour_df[["track_id", "L", "a", "b"]], pos, length, width)
        )
        pos = pos.loc[
            pos.track_id.isin(roles.track_id)
            & (pos.x.abs() <= length / 2 + 1.5)
            & (pos.y.abs() <= width / 2 + 1.5)
        ].copy()
        stitched = stage("stitching", lambda: stitch_tracks(pos, roles, fps))
        cleaned = stage("clean-up", lambda: clean_tracks(stitched, fps, segments))

        ball_dets = dets.copy(deep=False)
        ball_dets.attrs.update(league=spec.league, court_length=length, court_width=width)
        ball = stage("ball", lambda: select_ball(ball_dets, mappings, fps))

        role_by_id = roles.set_index("track_id").role.to_dict()
        clip_rows = [
            (r.frame, r.frame / fps, r.track_id, role_by_id.get(r.track_id, "unknown"), r.x, r.y, r.observed, r.confidence)
            for r in cleaned.itertuples()
        ] + [
            (r.frame, r.frame / fps, 0, "ball", r.x, r.y, r.observed, r.confidence)
            for r in ball.itertuples()
        ]
        meta = GameMeta(
            fps=fps,
            home=TeamMeta("Home", colours["home_colour"]),
            away=TeamMeta("Away", colours["away_colour"]),
            source="Broadcast extraction: visible tracks",
            n_frames=n,
            segments=segments,
            league=spec.league,
            court_length=length,
            court_width=width,
            source_video=str(Path(video).resolve()),
            video_start_s=reader.first / fps,
            home_attacks=config.home_attacks,
        )
        clip = Clip(meta, pd.DataFrame(clip_rows, columns=FRAME_COLUMNS), view=view)
        save_clip(clip, out_dir)
        errors = [m.error_m for m in mappings if m.usable and np.isfinite(m.error_m)]
        report = {
            "league": spec.league,
            "usable_frames": sum(m.usable for m in mappings),
            "n_frames": n,
            "people_tracks": int(clip.frames.loc[clip.frames.role.ne("ball"), "track_id"].nunique()),
            "ball_frames": len(ball),
            "mean_calibration_error_m": float(np.mean(errors)) if errors else None,
            "seconds_by_stage": timings,
        }
        (cache / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return clip
