"""Importers for basketball tracking feeds (generic JSON/Parquet/CSV and SportVU)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .extract.court_model import get_court_spec
from .tracking import Clip, GameMeta, Segment, TeamMeta

FEET_TO_METRES = 0.3048


def import_tracking_table(
    path: Path,
    league: str = "nba",
    fps: float = 25.0,
    home_name: str = "Home",
    away_name: str = "Away",
    home_colour: str = "#E63946",
    away_colour: str = "#2A6FDB",
    home_attacks: str | None = None,
    units: str = "m",
    origin: str = "centre",
) -> Clip:
    """Import a Parquet/CSV/JSON tracking table conforming to FRAME_COLUMNS."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"unsupported tracking file extension: {path.suffix}")

    spec = get_court_spec(league)
    df = df.copy()
    if "observed" not in df:
        df["observed"] = True
    if "confidence" not in df:
        df["confidence"] = 1.0
    if "t" not in df:
        df["t"] = df["frame"].astype(float) / fps
    scale = FEET_TO_METRES if units == "ft" else 1.0
    df["x"] = df["x"].astype(float) * scale
    df["y"] = df["y"].astype(float) * scale
    if origin == "corner":
        df["x"] = df["x"] - spec.half_length
        df["y"] = df["y"] - spec.half_width
    elif origin != "centre":
        raise ValueError("origin must be 'centre' or 'corner'")

    if df.empty:
        raise ValueError("tracking table is empty")
    min_frame = int(df["frame"].min())
    if min_frame != 0:
        df["frame"] = df["frame"] - min_frame
        df["t"] = df["frame"].astype(float) / fps
    n_frames = int(df["frame"].max()) + 1
    meta = GameMeta(
        fps=float(fps),
        home=TeamMeta(home_name, home_colour),
        away=TeamMeta(away_name, away_colour),
        source=f"Imported from {path.name}",
        n_frames=n_frames,
        segments=[Segment(0, n_frames - 1, True)],
        league=spec.league,
        court_length=spec.court_length,
        court_width=spec.court_width,
        home_attacks=home_attacks,
    )
    return Clip(meta, df)


def import_sportvu_json(
    path: Path,
    event_index: int = 0,
    fps: float = 25.0,
    league: str = "nba",
    home_attacks: str | None = None,
) -> Clip:
    """Import one possession event from a SportVU-style JSON file (feet -> metres)."""
    data = json.loads(Path(path).read_text())
    events = data.get("events", [])
    if not 0 <= event_index < len(events):
        raise ValueError(f"event_index {event_index} out of range (0..{len(events) - 1})")
    event = events[event_index]
    home_meta = event.get("home", {})
    away_meta = event.get("visitor", {})
    home_id = home_meta.get("teamid")
    away_id = away_meta.get("teamid")
    spec = get_court_spec(league)
    rows = []
    moments = event.get("moments", [])
    if not moments:
        raise ValueError("SportVU event contains no moments")
    for frame, moment in enumerate(moments):
        entities = moment[5] if len(moment) > 5 else []
        for entry in entities:
            team_id, entity_id, x_ft, y_ft = entry[:4]
            if team_id == -1 or entity_id == -1:
                role, tid = "ball", 0
            elif team_id == home_id:
                role, tid = "home", int(entity_id)
            elif team_id == away_id:
                role, tid = "away", int(entity_id)
            else:
                role, tid = "unknown", int(entity_id)
            x_m = float(x_ft) * FEET_TO_METRES - spec.half_length
            y_m = float(y_ft) * FEET_TO_METRES - spec.half_width
            if np.isfinite([x_m, y_m]).all():
                rows.append((frame, frame / fps, tid, role, x_m, y_m, True, 1.0))
    df = pd.DataFrame(
        rows,
        columns=["frame", "t", "track_id", "role", "x", "y", "observed", "confidence"],
    )
    meta = GameMeta(
        fps=float(fps),
        home=TeamMeta(str(home_meta.get("name", "Home")), "#E63946"),
        away=TeamMeta(str(away_meta.get("name", "Away")), "#2A6FDB"),
        source=f"SportVU event {event.get('eventId', event_index)} ({Path(path).name})",
        n_frames=len(moments),
        segments=[Segment(0, len(moments) - 1, True)],
        league=spec.league,
        court_length=spec.court_length,
        court_width=spec.court_width,
        home_attacks=home_attacks,
    )
    return Clip(meta, df)
