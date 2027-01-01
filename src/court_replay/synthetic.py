"""Deterministic offline 5v5 basketball possession demo (no GPU or video needed)."""

import numpy as np
import pandas as pd

from .extract.court_model import get_court_spec
from .tracking import Clip, GameMeta, Segment, TeamMeta


def _interp(keyframes: list[tuple[float, float, float]], times: np.ndarray) -> np.ndarray:
    ks = np.asarray(keyframes, dtype=float)
    x = np.interp(times, ks[:, 0], ks[:, 1])
    y = np.interp(times, ks[:, 0], ks[:, 2])
    return np.column_stack((x, y))


def synthetic_clip(
    league: str = "nba",
    fps: float = 30.0,
    duration_s: float = 10.0,
) -> Clip:
    """Generate a realistic 5v5 high pick-and-roll -> drive -> kick-out possession."""
    spec = get_court_spec(league)
    n_frames = round(duration_s * fps)
    times = np.arange(n_frames, dtype=float) / fps
    scale_x = spec.court_length / 28.65
    scale_y = spec.court_width / 15.24

    def s(pts: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
        return [(t, x * scale_x, y * scale_y) for t, x, y in pts]

    # Home offense attacking RIGHT basket (+x)
    tracks: dict[int, tuple[str, np.ndarray]] = {
        # Track 1: PG — brings ball up, snakes high PnR, drives paint, kicks out
        1: ("home", _interp(s([
            (0.0, -1.5, 0.2),
            (1.6, 5.2, 0.0),
            (2.6, 6.2, 0.5),
            (3.6, 7.6, 2.2),
            (4.8, 10.6, 1.3),
            (5.7, 11.4, 0.9),
            (7.0, 9.2, 1.8),
            (8.5, 6.4, 0.2),
            (10.0, 5.8, -0.4),
        ]), times)),
        # Track 2: SG — deep near corner 3 spacer, receives kick-out, swings ball
        2: ("home", _interp(s([
            (0.0, 7.0, 6.4),
            (2.0, 12.6, 6.6),
            (5.0, 13.0, 6.6),
            (6.5, 13.0, 6.5),
            (8.0, 12.8, 6.3),
            (10.0, 12.5, 6.0),
        ]), times)),
        # Track 3: SF — far wing / slot spacer, receives extra pass for 3PT look
        3: ("home", _interp(s([
            (0.0, 6.5, -5.8),
            (2.5, 9.0, -6.2),
            (5.5, 7.2, -5.2),
            (7.5, 6.8, -4.4),
            (9.0, 6.9, -4.1),
            (10.0, 7.1, -3.9),
        ]), times)),
        # Track 4: PF — far corner gravity spacer, flashes baseline
        4: ("home", _interp(s([
            (0.0, 8.2, -6.4),
            (2.2, 12.7, -6.6),
            (4.5, 12.2, -5.8),
            (6.2, 11.6, -2.5),
            (8.0, 11.2, -1.8),
            (10.0, 11.5, -1.4),
        ]), times)),
        # Track 5: C — sets high screen (t=2.4..3.7) then rolls to rim
        5: ("home", _interp(s([
            (0.0, 4.0, -1.6),
            (1.6, 7.1, -0.8),
            (2.4, 7.35, -0.35),
            (3.7, 7.35, -0.35),
            (4.8, 9.8, -0.9),
            (6.0, 12.1, -0.8),
            (8.0, 12.0, 0.2),
            (10.0, 11.9, 0.4),
        ]), times)),
        # Away defense
        # Track 6: PG defender — fights over high screen, recovers toward lane
        6: ("away", _interp(s([
            (0.0, 2.5, 0.1),
            (1.6, 6.8, 0.0),
            (2.4, 7.9, 0.35),
            (3.7, 8.1, 0.55),
            (4.8, 10.9, 0.4),
            (5.7, 11.9, 0.6),
            (7.5, 9.9, 1.3),
            (10.0, 7.5, 0.1),
        ]), times)),
        # Track 7: SG defender — sinks on help, sprints out to closeout corner 3
        7: ("away", _interp(s([
            (0.0, 8.5, 5.2),
            (2.5, 11.9, 4.9),
            (4.8, 11.6, 2.8),
            (5.7, 11.7, 2.3),
            (6.5, 12.6, 5.2),
            (7.5, 12.5, 5.5),
            (10.0, 12.2, 5.4),
        ]), times)),
        # Track 8: SF defender — top/wing shell defender, contests extra pass
        8: ("away", _interp(s([
            (0.0, 8.0, -4.6),
            (2.5, 10.0, -4.5),
            (5.5, 9.6, -2.6),
            (7.5, 8.3, -3.5),
            (8.6, 7.6, -3.9),
            (10.0, 7.7, -3.7),
        ]), times)),
        # Track 9: PF defender — low-man tag on roller, recovers out
        9: ("away", _interp(s([
            (0.0, 9.8, -5.0),
            (2.5, 12.2, -4.2),
            (4.8, 11.8, -2.2),
            (6.0, 12.3, -1.6),
            (8.0, 12.0, -1.5),
            (10.0, 12.1, -1.2),
        ]), times)),
        # Track 10: C defender — drop coverage anchor protecting the paint
        10: ("away", _interp(s([
            (0.0, 8.2, -0.5),
            (2.0, 9.6, -0.4),
            (3.7, 10.1, 0.2),
            (4.8, 11.5, 0.5),
            (6.0, 12.4, -0.2),
            (8.0, 12.5, 0.3),
            (10.0, 12.4, 0.4),
        ]), times)),
        # Track 11: Referee trailing on far sideline
        11: ("referee", _interp(s([
            (0.0, 1.5, -7.2),
            (5.0, 8.5, -7.2),
            (10.0, 10.5, -7.2),
        ]), times)),
    }

    # Basketball path: dribbled by PG (1) -> crisp kick-out pass to SG (2) at 5.75..6.15 ->
    # extra swing pass to SF (3) at 7.35..7.80 -> catch/rise by SF (3) -> arc toward rim
    ball_xy = np.zeros((n_frames, 2), dtype=float)
    rim_x = spec.half_length - spec.rim_offset_from_baseline
    for f, t in enumerate(times):
        if t < 5.75:
            ball_xy[f] = tracks[1][1][f] + [0.35 * scale_x, 0.12 * scale_y]
        elif t < 6.15:
            u = (t - 5.75) / 0.40
            p0 = tracks[1][1][f] + [0.3, 0.1]
            p1 = tracks[2][1][f] + [-0.25, -0.1]
            ball_xy[f] = (1 - u) * p0 + u * p1
        elif t < 7.35:
            ball_xy[f] = tracks[2][1][f] + [-0.25, -0.1]
        elif t < 7.80:
            u = (t - 7.35) / 0.45
            p0 = tracks[2][1][f]
            p1 = tracks[3][1][f]
            ball_xy[f] = (1 - u) * p0 + u * p1
        elif t < 9.10:
            ball_xy[f] = tracks[3][1][f] + [0.25, 0.0]
        else:
            u = min(1.0, (t - 9.10) / 0.90)
            p0 = tracks[3][1][f] + [0.25, 0.0]
            p1 = np.array([rim_x, 0.0])
            ball_xy[f] = (1 - u) * p0 + u * p1

    rows = []
    for f, t in enumerate(times):
        for tid, (role, xy) in tracks.items():
            rows.append((f, t, tid, role, float(xy[f, 0]), float(xy[f, 1]), True, 1.0))
        rows.append((f, t, 0, "ball", float(ball_xy[f, 0]), float(ball_xy[f, 1]), True, 1.0))

    frames = pd.DataFrame(
        rows,
        columns=["frame", "t", "track_id", "role", "x", "y", "observed", "confidence"],
    )
    meta = GameMeta(
        fps=float(fps),
        home=TeamMeta("Crimson", "#E63946"),
        away=TeamMeta("Cobalt", "#2A6FDB"),
        source=f"Synthetic 5v5 {spec.league.upper()} pick-and-roll demo",
        n_frames=n_frames,
        segments=[Segment(0, n_frames - 1, True)],
        league=spec.league,
        court_length=spec.court_length,
        court_width=spec.court_width,
        home_attacks="right",
    )
    return Clip(meta, frames)
