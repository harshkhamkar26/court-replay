"""FastAPI web dashboard backend powering the interactive court-replay UI/UX."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, HTMLResponse

from . import stats
from .extract.court_model import get_court_spec, paint_polygon, rim_position
from .renderer import Renderer, RenderOptions
from .synthetic import synthetic_clip

UI_DIR = Path(__file__).resolve().parent / "web_ui"
ROOT_DIR = Path(__file__).resolve().parents[2]


def _num(val):
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    if pd.isna(val):
        return None
    return round(float(val), 4)


@lru_cache(maxsize=2)
def _load_league(league: str):
    key = league.lower()
    if key not in ("nba", "fiba"):
        raise ValueError("league must be 'nba' or 'fiba'")
    clip = synthetic_clip(league=key)
    spec = get_court_spec(key)
    summary = stats.summary(clip)
    series = stats.position_series(clip)
    shares, passes = stats.cumulative_team_stats(clip)
    smooth = stats.smoothed_speed(clip)
    kin = stats.track_kinematics(clip)
    owners = stats.possession(clip)

    smooth_map = {
        (int(r.frame), int(r.track_id)): _num(r.speed_mps)
        for r in smooth.itertuples(index=False)
    }
    kin_map = {
        (int(r.frame), int(r.track_id)): _num(r.cum_distance_m)
        for r in kin.itertuples(index=False)
    }

    frames = []
    ball_df = clip.frames.loc[clip.frames.role.eq("ball")].set_index("frame")
    for f in range(clip.meta.n_frames):
        sub = clip.at(f)
        entities = []
        for r in sub.itertuples(index=False):
            tid = int(r.track_id)
            entities.append(
                {
                    "id": tid,
                    "role": str(r.role),
                    "x": round(float(r.x), 3),
                    "y": round(float(r.y), 3),
                    "obs": bool(r.observed),
                    "spd": smooth_map.get((f, tid)),
                    "dist": kin_map.get((f, tid)),
                }
            )
        b_zone = None
        if f in ball_df.index:
            b = ball_df.loc[f]
            if isinstance(b, pd.DataFrame):
                b = b.iloc[0]
            b_zone = stats.classify_shot_zone(float(b.x), float(b.y), "right", spec)
        row = series.iloc[f]
        owner = owners.iloc[f]
        frames.append(
            {
                "f": f,
                "t": round(f / clip.meta.fps, 3),
                "entities": entities,
                "poss_home": round(float(shares[f, 0]), 4),
                "poss_away": round(float(shares[f, 1]), 4),
                "passes_home": int(passes[f, 0]),
                "passes_away": int(passes[f, 1]),
                "space_home": _num(row["home_space"]),
                "space_away": _num(row["away_space"]),
                "area_home": _num(row["home_area"]),
                "area_away": _num(row["away_area"]),
                "spacing_home": _num(row["home_spacing_index"]),
                "spacing_away": _num(row["away_spacing_index"]),
                "shell_home": _num(row["home_shell"]),
                "shell_away": _num(row["away_shell"]),
                "shell_home_x": _num(row["home_shell_x"]),
                "shell_away_x": _num(row["away_shell_x"]),
                "pressure_m": _num(row["pressure_m"]),
                "closeout_mps": _num(row["closeout_mps"]),
                "paint_home": _num(row["home_paint_count"]),
                "paint_away": _num(row["away_paint_count"]),
                "owner_id": None if pd.isna(owner.owner_track_id) else int(owner.owner_track_id),
                "owner_role": None if pd.isna(owner.owner_role) else str(owner.owner_role),
                "ball_zone": b_zone,
            }
        )

    payload = {
        "meta": {
            "league": spec.league,
            "fps": clip.meta.fps,
            "n_frames": clip.meta.n_frames,
            "duration_s": round(clip.duration, 2),
            "home": asdict(clip.meta.home),
            "away": asdict(clip.meta.away),
            "source": clip.meta.source,
            "home_attacks": clip.meta.home_attacks,
        },
        "spec": {
            **asdict(spec),
            "half_length": spec.half_length,
            "half_width": spec.half_width,
            "half_court_area": spec.half_court_area,
            "three_break_dx": spec.three_break_dx,
            "rim_left": list(rim_position("left", spec)),
            "rim_right": list(rim_position("right", spec)),
            "paint_left": paint_polygon("left", spec).tolist(),
            "paint_right": paint_polygon("right", spec).tolist(),
        },
        "summary": summary,
        "frames": frames,
    }
    return clip, payload


@lru_cache(maxsize=2)
def _get_renderer(league: str) -> Renderer:
    clip, _ = _load_league(league)
    return Renderer(clip)


app = FastAPI(title="court-replay Studio", version="0.1.0")


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = UI_DIR / "index.html"
    if not html_path.is_file():
        raise HTTPException(status_code=404, detail="UI bundle missing")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/data")
def get_data(league: str = Query("nba", pattern="^(nba|fiba)$")):
    _, payload = _load_league(league)
    return payload


@app.get("/api/frame")
def get_skia_frame(
    league: str = Query("nba", pattern="^(nba|fiba)$"),
    frame: int = Query(155, ge=0),
    trails: bool = True,
    shape: bool = True,
    control: bool = True,
    lines: bool = True,
    pressure: bool = True,
    heatmap: str = Query("none", pattern="^(none|home|away|selected)$"),
    labels: str = Query("speed", pattern="^(id|speed|off)$"),
    selected: int | None = None,
):
    clip, _ = _load_league(league)
    f = min(frame, clip.meta.n_frames - 1)
    renderer = _get_renderer(league)
    opts = RenderOptions(
        width=1280,
        height=720,
        trails=trails,
        shape=shape,
        control=control,
        lines=lines,
        pressure=pressure,
        heatmap=None if heatmap == "none" else heatmap,
        labels=labels,
        selected_track=selected,
    )
    rgb = renderer.frame_image(f, opts)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, png = cv2.imencode(".png", bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="PNG encode failed")
    return Response(content=png.tobytes(), media_type="image/png")


@app.get("/media/demo.mp4")
def demo_mp4():
    path = ROOT_DIR / "build" / "demo.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="build/demo.mp4 not generated yet")
    return FileResponse(path, media_type="video/mp4")


@app.get("/media/demo.png")
def demo_png():
    path = ROOT_DIR / "docs" / "images" / "demo.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="docs/images/demo.png not found")
    return FileResponse(path, media_type="image/png")
