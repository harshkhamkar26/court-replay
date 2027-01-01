"""Pure numpy/pandas/scipy basketball spatial telemetry engine (zero CV imports)."""

import math

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from .extract.court_model import get_court_spec, paint_polygon, rim_position
from .tracking import Clip

SPRINT_THRESHOLD_MPS = 5.5
MAX_SPEED_MPS = 10.5
POSSESSION_RADIUS_M = 1.6


def _usable_rows(clip: Clip) -> pd.DataFrame:
    usable = clip._usable
    df = clip.frames
    return df.loc[df.observed & usable[df.frame.to_numpy()]]


def _spec(clip: Clip):
    return get_court_spec(
        clip.meta.league, clip.meta.court_length, clip.meta.court_width
    )


def track_kinematics(clip: Clip, max_speed: float = MAX_SPEED_MPS) -> pd.DataFrame:
    df = (
        clip.frames.loc[clip.frames.role != "ball"]
        .sort_values(["track_id", "frame"])
        .copy()
    )
    if df.empty:
        return pd.DataFrame(
            columns=["frame", "track_id", "speed_mps", "cum_distance_m"]
        )
    groups = df.groupby("track_id", sort=False)
    dx, dy = groups.x.diff(), groups.y.diff()
    distance = np.hypot(dx, dy)
    eligible = df.observed & clip._usable[df.frame.to_numpy()]
    previous_eligible = eligible.groupby(df.track_id).shift(fill_value=False)
    valid = groups.frame.diff().eq(1) & eligible & previous_eligible
    speed = distance * clip.meta.fps
    valid &= speed.le(max_speed)
    result = df[["frame", "track_id"]].copy()
    result["speed_mps"] = speed.where(valid)
    result["cum_distance_m"] = distance.where(valid, 0).groupby(df.track_id).cumsum()
    return result.sort_values(["frame", "track_id"]).reset_index(drop=True)


def smoothed_speed(
    clip: Clip, window_s: float = 0.5, max_speed: float = MAX_SPEED_MPS
) -> pd.DataFrame:
    """Centred displacement speed (0.5 s default for basketball bursts)."""
    if (
        not math.isfinite(window_s)
        or window_s <= 0
        or not math.isfinite(max_speed)
        or max_speed <= 0
    ):
        raise ValueError("window and max speed must be positive")
    k = max(1, round(window_s * clip.meta.fps / 2))
    df = clip.frames.loc[clip.frames.role.isin(["home", "away"])].sort_values(
        ["track_id", "frame"]
    )
    parts = []
    for _, group in df.groupby("track_id", sort=False):
        frames = group.frame.to_numpy()
        xy = group[["x", "y"]].to_numpy(dtype=float)
        eligible = group.observed.to_numpy() & clip._usable[frames]
        speeds = np.full(len(group), np.nan)
        if len(group) > 2 * k:
            count = np.concatenate(([0], np.cumsum(~eligible)))
            valid = (frames[2 * k :] - frames[: -2 * k] == 2 * k) & (
                count[2 * k + 1 :] - count[: -2 * k - 1] == 0
            )
            values = (
                np.linalg.norm(xy[2 * k :] - xy[: -2 * k], axis=1)
                * clip.meta.fps
                / (2 * k)
            )
            speeds[k:-k] = np.where(valid & (values <= max_speed), values, np.nan)
        part = group[["frame", "track_id"]].copy()
        part["speed_mps"] = speeds
        parts.append(part)
    if not parts:
        return pd.DataFrame(
            {
                "frame": pd.Series(dtype="int32"),
                "track_id": pd.Series(dtype="int32"),
                "speed_mps": pd.Series(dtype=float),
            }
        )
    return pd.concat(parts).sort_values(["frame", "track_id"]).reset_index(drop=True)


def sprints(
    clip: Clip,
    threshold_mps: float = SPRINT_THRESHOLD_MPS,
    min_duration_s: float = 0.6,
) -> pd.DataFrame:
    """High-intensity basketball bursts; merges unknown NaN gaps."""
    if (
        not math.isfinite(threshold_mps)
        or threshold_mps <= 0
        or not math.isfinite(min_duration_s)
        or min_duration_s <= 0
    ):
        raise ValueError("sprint threshold and duration must be positive")
    data = smoothed_speed(clip)
    rows = []
    for track, group in data.groupby("track_id", sort=False):
        group = group.sort_values("frame")
        runs = (group.speed_mps.notna() & (group.speed_mps < threshold_mps)).cumsum()
        high = group.loc[group.speed_mps >= threshold_mps]
        for _, run in high.groupby(runs.loc[high.index]):
            if len(run) / clip.meta.fps >= min_duration_s:
                rows.append(
                    (
                        int(track),
                        int(run.frame.iloc[0]),
                        int(run.frame.iloc[-1]),
                        float(run.speed_mps.max()),
                    )
                )
    return pd.DataFrame(
        rows, columns=["track_id", "start_frame", "end_frame", "top_speed_mps"]
    )


def possession(clip: Clip, radius_m: float = POSSESSION_RADIUS_M) -> pd.DataFrame:
    result = pd.DataFrame({"frame": np.arange(clip.meta.n_frames, dtype="int32")})
    df = _usable_rows(clip)
    balls = df.loc[df.role == "ball", ["frame", "x", "y"]].drop_duplicates("frame")
    players = df.loc[df.role.isin(["home", "away"])]
    near = players.merge(balls, on="frame", suffixes=("", "_ball"))
    near["distance"] = np.hypot(near.x - near.x_ball, near.y - near.y_ball)
    owners = (
        near.loc[near.distance <= radius_m]
        .sort_values(["distance", "track_id"])
        .drop_duplicates("frame")
        .set_index("frame")
    )
    result["owner_track_id"] = result.frame.map(owners.track_id).astype("Int32")
    result["owner_role"] = result.frame.map(owners.role).astype("string")
    return result


def _share(owners: pd.DataFrame) -> dict[str, float]:
    counts = owners.owner_role.value_counts()
    total = int(counts.sum())
    return {
        role: float(counts.get(role, 0) / total) if total else 0.0
        for role in ("home", "away")
    }


def possession_share(clip: Clip) -> dict[str, float]:
    return _share(possession(clip))


def _pass_events(owners: pd.DataFrame, min_hold_frames: int = 15) -> np.ndarray:
    """Count same-team track-to-track pass transitions, ignoring brief airborne fly-bys."""
    events = np.zeros((len(owners), 2), dtype=np.int64)
    known = owners.dropna()
    if known.empty:
        return events
    ids = known.owner_track_id.to_numpy(dtype=np.int64)
    roles = known.owner_role.to_numpy(dtype=str)
    idxs = known.index.to_numpy(dtype=np.int64)

    prev_id: int | None = None
    prev_role: str | None = None
    run_start = 0
    while run_start < len(ids):
        cur_id = int(ids[run_start])
        cur_role = str(roles[run_start])
        run_end = run_start + 1
        while (
            run_end < len(ids)
            and int(ids[run_end]) == cur_id
            and str(roles[run_end]) == cur_role
        ):
            run_end += 1
        run_len = run_end - run_start
        if run_len >= min_hold_frames:
            if prev_id is not None and cur_id != prev_id and cur_role == prev_role:
                events[idxs[run_start], 0 if cur_role == "home" else 1] = 1
            prev_id, prev_role = cur_id, cur_role
        run_start = run_end
    return events


def pass_count(clip: Clip) -> dict[str, int]:
    totals = _pass_events(possession(clip)).sum(axis=0)
    return {role: int(totals[i]) for i, role in enumerate(("home", "away"))}


def cumulative_team_stats(clip: Clip) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive running possession shares and pass counts; columns home, away."""
    owners = possession(clip)
    counts = np.column_stack(
        [
            owners.owner_role.eq(role).fillna(False).to_numpy(dtype=bool)
            for role in ("home", "away")
        ]
    ).cumsum(axis=0)
    total = counts.sum(axis=1, keepdims=True)
    shares = np.divide(
        counts, total, out=np.zeros(counts.shape, dtype=float), where=total != 0
    )
    return shares, _pass_events(owners).cumsum(axis=0)


def heatmap(clip: Clip, role: str, cell_m: float = 0.5) -> np.ndarray:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    df = _usable_rows(clip)
    df = df.loc[df.role == role]
    length, width = clip.meta.court_length, clip.meta.court_width
    xedges = (
        np.minimum(np.arange(math.ceil(length / cell_m) + 1) * cell_m, length)
        - length / 2
    )
    yedges = (
        np.minimum(np.arange(math.ceil(width / cell_m) + 1) * cell_m, width) - width / 2
    )
    return np.histogram2d(df.y, df.x, bins=(yedges, xedges))[0].astype("int64")


def player_heatmap(clip: Clip, track_id: int, cell_m: float = 0.5) -> np.ndarray:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    df = _usable_rows(clip)
    df = df.loc[df.track_id == track_id]
    length, width = clip.meta.court_length, clip.meta.court_width
    xedges = (
        np.minimum(np.arange(math.ceil(length / cell_m) + 1) * cell_m, length)
        - length / 2
    )
    yedges = (
        np.minimum(np.arange(math.ceil(width / cell_m) + 1) * cell_m, width) - width / 2
    )
    return np.histogram2d(df.y, df.x, bins=(yedges, xedges))[0].astype("int64")


def _hull(points: np.ndarray) -> np.ndarray:
    pts = sorted(set(map(tuple, points)))
    if len(pts) < 3:
        return np.empty((0, 2), dtype=float)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2:
                a, b = out[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0:
                    break
                out.pop()
            out.append(p)
        return out

    hull = half(pts)[:-1] + half(reversed(pts))[:-1]
    return np.asarray(hull, dtype=float) if len(hull) >= 3 else np.empty((0, 2))


def _poly_area(hull: np.ndarray) -> float:
    if len(hull) < 3:
        return 0.0
    return float(
        abs(
            np.sum(
                hull[:, 0] * np.roll(hull[:, 1], -1)
                - hull[:, 1] * np.roll(hull[:, 0], -1)
            )
        )
        / 2.0
    )


def _inside(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    pos = np.ones(len(points), dtype=bool)
    neg = pos.copy()
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        cross = (b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (
            points[:, 0] - a[0]
        )
        pos &= cross >= -1e-6
        neg &= cross <= 1e-6
    return pos | neg


def _position_points(clip: Clip) -> dict:
    if not hasattr(clip, "_position_points"):
        df = _usable_rows(clip)
        df = df.loc[df.role.isin(["home", "away"])]
        clip._position_points = {
            (int(f), str(role)): g[["x", "y"]].to_numpy(dtype=np.float32)
            for (f, role), g in df.groupby(["frame", "role"], sort=False)
        }
    return clip._position_points


def team_shape_hull(clip: Clip, frame: int, role: str) -> np.ndarray:
    if role not in ("home", "away") or not clip.usable(frame):
        return np.empty((0, 2), dtype=float)
    points = _position_points(clip).get((frame, role), np.empty((0, 2)))
    return _hull(points) if len(points) >= 3 else np.empty((0, 2))


def spacing_metrics(clip: Clip, frame: int, role: str) -> dict | None:
    """Convex-hull spacing area, half-court gravity ratio, and avg teammate distance."""
    if role not in ("home", "away") or not clip.usable(frame):
        return None
    points = _position_points(clip).get((frame, role), np.empty((0, 2)))
    if len(points) < 3:
        return None
    hull = _hull(points)
    area = _poly_area(hull)
    avg_pair = float(np.mean(pdist(points)))
    spec = _spec(clip)
    return {
        "n": int(len(points)),
        "width_m": float(np.ptp(points[:, 1])),
        "length_m": float(np.ptp(points[:, 0])),
        "area_m2": area,
        "spacing_index": float(area / spec.half_court_area),
        "avg_pairwise_m": avg_pair,
        "centroid": tuple(map(float, points.mean(axis=0))),
    }


def attack_directions(clip: Clip) -> dict[str, int] | None:
    if clip.meta.home_attacks is not None:
        sign = 1 if clip.meta.home_attacks == "right" else -1
        return {"home": sign, "away": -sign}
    df = _usable_rows(clip)
    df = df.loc[df.role.isin(["home", "away"])]
    if df.empty:
        return None
    med_x = df.x.median()
    if not np.isfinite(med_x) or abs(med_x) < 2.0:
        return None
    # Half-court basketball inference: attacking team typically matches ball side;
    # fallback to side where median players operate.
    owners = possession(clip).dropna()
    if owners.empty:
        return None
    dom_role = str(owners.owner_role.mode().iloc[0])
    attack_sign = 1 if med_x > 0 else -1
    if dom_role == "home":
        return {"home": attack_sign, "away": -attack_sign}
    return {"home": -attack_sign, "away": attack_sign}


def defensive_shell(clip: Clip, frame: int, role: str) -> dict | None:
    """Deepest help defender distance from the defended baseline/basket."""
    directions = attack_directions(clip)
    if not directions or role not in directions or not clip.usable(frame):
        return None
    points = _position_points(clip).get((frame, role), np.empty((0, 2)))
    if len(points) < 3:
        return None
    # A defending team protects the basket in direction +def_sign * hl,
    # i.e. opposite to its own attacking direction.
    attack_sign = directions[role]
    x = float(points[np.argmin(attack_sign * points[:, 0]), 0])
    polygon = clip.visible_polygon(frame)
    edge = clip.meta.court_width / 2 - 0.3
    if (
        polygon is None
        or not _inside(polygon, np.array([[x, -edge], [x, edge]])).all()
    ):
        return None
    depth_m = float(attack_sign * x + clip.meta.court_length / 2)
    return {"x": x, "depth_m": depth_m}


def paint_touches(clip: Clip, frame: int, role: str) -> dict | None:
    """Count players inside the attacked paint & nearest player distance to rim."""
    directions = attack_directions(clip)
    if not directions or role not in directions or not clip.usable(frame):
        return None
    df = clip.at(frame)
    sub = df.loc[df.observed & df.role.eq(role)]
    if sub.empty:
        return None
    spec = _spec(clip)
    side = "right" if directions[role] > 0 else "left"
    poly = paint_polygon(side, spec)
    pts = sub[["x", "y"]].to_numpy(dtype=float)
    inside = _inside(poly, pts)
    rim = np.asarray(rim_position(side, spec), dtype=float)
    dists = np.linalg.norm(pts - rim, axis=1)
    return {
        "side": side,
        "count": int(inside.sum()),
        "track_ids": [int(t) for t in sub.loc[inside, "track_id"]],
        "nearest_rim_m": float(dists.min()),
        "in_restricted": int((dists <= spec.restricted_radius).sum()),
    }


def classify_shot_zone(x: float, y: float, side: str, spec=None) -> str:
    """Classify a court coordinate relative to the target basket ('left' or 'right')."""
    if spec is None:
        spec = get_court_spec("nba")
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    sign = 1.0 if side == "right" else -1.0
    if sign * x < 0:
        return "Backcourt"
    rx, ry = rim_position(side, spec)
    dist = math.hypot(x - rx, y - ry)
    if dist <= spec.restricted_radius:
        return "Restricted Area"
    poly = paint_polygon(side, spec)
    if _inside(poly, np.array([[x, y]], dtype=float))[0]:
        return "Paint Non-RA"
    base_x = sign * spec.half_length
    break_x = rx - sign * spec.three_break_dx
    in_corner_x = (break_x <= x <= base_x) if side == "right" else (base_x <= x <= break_x)
    if in_corner_x and abs(y) >= spec.corner_three_y:
        return "Corner 3"
    if not in_corner_x and dist >= spec.three_arc_radius:
        return "Above-the-Break 3"
    return "Mid-Range"


def ball_pressure(clip: Clip, frame: int) -> dict | None:
    """Nearest defender distance (m) & closing velocity (m/s) to the ball handler."""
    if not clip.usable(frame):
        return None
    owners = _cached_possession(clip)
    row = owners.iloc[frame]
    if pd.isna(row.owner_track_id) or pd.isna(row.owner_role):
        return None
    owner_id = int(row.owner_track_id)
    owner_role = str(row.owner_role)
    def_role = "away" if owner_role == "home" else "home"
    cur = clip.at(frame)
    handler_rows = cur.loc[cur.observed & cur.track_id.eq(owner_id)]
    defenders = cur.loc[cur.observed & cur.role.eq(def_role)]
    if handler_rows.empty or defenders.empty:
        return None
    hxy = handler_rows[["x", "y"]].iloc[0].to_numpy(dtype=float)
    dxy = defenders[["x", "y"]].to_numpy(dtype=float)
    dists = np.linalg.norm(dxy - hxy, axis=1)
    idx = int(np.argmin(dists))
    defender_id = int(defenders.iloc[idx]["track_id"])
    dist_now = float(dists[idx])

    closeout_mps = None
    if frame > 0 and clip.usable(frame - 1):
        prev = clip.at(frame - 1)
        ph = prev.loc[prev.observed & prev.track_id.eq(owner_id)]
        pd_row = prev.loc[prev.observed & prev.track_id.eq(defender_id)]
        if not ph.empty and not pd_row.empty:
            prev_dist = float(
                np.linalg.norm(
                    pd_row[["x", "y"]].iloc[0].to_numpy(dtype=float)
                    - ph[["x", "y"]].iloc[0].to_numpy(dtype=float)
                )
            )
            closeout_mps = (prev_dist - dist_now) * clip.meta.fps
    return {
        "owner_track_id": owner_id,
        "owner_role": owner_role,
        "defender_track_id": defender_id,
        "distance_m": dist_now,
        "closeout_mps": closeout_mps,
        "owner_xy": (float(hxy[0]), float(hxy[1])),
        "defender_xy": (float(dxy[idx, 0]), float(dxy[idx, 1])),
    }


def screen_events(
    clip: Clip, radius_m: float = 1.6, min_duration_s: float = 0.35
) -> pd.DataFrame:
    """Heuristic on-ball pick-and-roll screen detector."""
    owners = _cached_possession(clip)
    hits: dict[tuple[int, int], list[int]] = {}
    for f in range(clip.meta.n_frames):
        if not clip.usable(f):
            continue
        p = ball_pressure(clip, f)
        if p is None:
            continue
        owner_id = p["owner_track_id"]
        owner_role = p["owner_role"]
        def_id = p["defender_track_id"]
        dxy = np.asarray(p["defender_xy"], dtype=float)
        cur = clip.at(f)
        mates = cur.loc[
            cur.observed & cur.role.eq(owner_role) & cur.track_id.ne(owner_id)
        ]
        if mates.empty:
            continue
        dists = np.linalg.norm(mates[["x", "y"]].to_numpy(dtype=float) - dxy, axis=1)
        for tid in mates.loc[dists <= radius_m, "track_id"]:
            hits.setdefault((int(tid), def_id), []).append(f)

    min_frames = max(2, round(min_duration_s * clip.meta.fps))
    rows = []
    for (screener_id, defender_id), frames in hits.items():
        frames = sorted(frames)
        start = prev = frames[0]
        for f in frames[1:] + [None]:
            if f is None or f > prev + 2:
                if prev - start + 1 >= min_frames:
                    rows.append((screener_id, defender_id, start, prev))
                if f is not None:
                    start = f
            if f is not None:
                prev = f
    return pd.DataFrame(
        rows, columns=["screener_track_id", "defender_track_id", "start_frame", "end_frame"]
    )


def _cached_possession(clip: Clip) -> pd.DataFrame:
    if not hasattr(clip, "_cached_possession"):
        clip._cached_possession = possession(clip)
    return clip._cached_possession


def space_control(
    clip: Clip, frame: int, cell_m: float = 0.5
) -> tuple[np.ndarray, dict[str, float]] | None:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    if not clip.usable(frame):
        return None
    data = _position_points(clip)
    points = [data.get((frame, r), np.empty((0, 2))) for r in ("home", "away")]
    if any(len(p) < 3 for p in points):
        return None
    polygon = clip.visible_polygon(frame)
    if polygon is None:
        return None
    nx = max(1, round(clip.meta.court_length / cell_m))
    ny = max(1, round(clip.meta.court_width / cell_m))
    xs = ((np.arange(nx, dtype=np.float32) + 0.5) / nx - 0.5) * clip.meta.court_length
    ys = ((np.arange(ny, dtype=np.float32) + 0.5) / ny - 0.5) * clip.meta.court_width
    distances = [
        np.min(
            (xs[None, :, None] - p[:, 0]) ** 2 + (ys[:, None, None] - p[:, 1]) ** 2,
            axis=2,
        )
        for p in points
    ]
    grid = np.where(
        distances[0] < distances[1], 0, np.where(distances[1] < distances[0], 1, -1)
    ).astype("int8")
    if clip.view is None:
        visible = np.ones(grid.shape, dtype=bool)
    else:
        xx, yy = np.meshgrid(xs, ys)
        visible = _inside(polygon, np.column_stack((xx.ravel(), yy.ravel()))).reshape(
            ny, nx
        )
    grid[~visible] = -1
    count = int(visible.sum())
    if count == 0:
        return None
    return grid, {
        role: float(np.count_nonzero(grid == i) / count)
        for i, role in enumerate(("home", "away"))
    }


def position_series(clip: Clip) -> pd.DataFrame:
    """Precomputed per-frame spatial telemetry for instant viewer scrubbing."""
    key = (clip.meta.home_attacks, clip.meta.league)
    if getattr(clip, "_position_series_key", object()) == key:
        return clip._position_series
    directions = attack_directions(clip)
    cols = [
        "home_width",
        "home_length",
        "home_area",
        "home_spacing_index",
        "home_shell",
        "home_shell_x",
        "home_n",
        "away_width",
        "away_length",
        "away_area",
        "away_spacing_index",
        "away_shell",
        "away_shell_x",
        "away_n",
        "home_space",
        "away_space",
        "pressure_m",
        "closeout_mps",
        "home_paint_count",
        "away_paint_count",
    ]
    vals = np.full((clip.meta.n_frames, len(cols)), np.nan)
    for f in range(clip.meta.n_frames):
        if not clip.usable(f):
            continue
        for i, role in enumerate(("home", "away")):
            off = i * 7
            sp = spacing_metrics(clip, f, role)
            if sp is not None:
                vals[f, off : off + 4] = (
                    sp["width_m"],
                    sp["length_m"],
                    sp["area_m2"],
                    sp["spacing_index"],
                )
                vals[f, off + 6] = sp["n"]
            sh = defensive_shell(clip, f, role)
            if sh is not None:
                vals[f, off + 4] = sh["depth_m"]
                vals[f, off + 5] = sh["x"]
        ctrl = space_control(clip, f, cell_m=0.5)
        if ctrl is not None:
            vals[f, 14], vals[f, 15] = ctrl[1]["home"], ctrl[1]["away"]
        bp = ball_pressure(clip, f)
        if bp is not None:
            vals[f, 16] = bp["distance_m"]
            if bp["closeout_mps"] is not None:
                vals[f, 17] = bp["closeout_mps"]
        if directions:
            for j, role in enumerate(("home", "away")):
                pt = paint_touches(clip, f, role)
                if pt is not None:
                    vals[f, 18 + j] = pt["count"]
    clip._position_series = pd.DataFrame(vals, columns=cols)
    clip._position_series_key = key
    return clip._position_series


def _clean_num(val):
    return float(val) if pd.notna(val) and np.isfinite(val) else None


def summary(clip: Clip) -> dict:
    """Strict-JSON basketball clip telemetry summary (zero NaN values)."""
    owners = _cached_possession(clip)
    kinetics = track_kinematics(clip)
    observed = _usable_rows(clip).groupby("track_id").size()
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
    smooth = smoothed_speed(clip).groupby("track_id").speed_mps.max()
    burst_counts = sprints(clip).groupby("track_id").size()
    tracks = {}
    for track, group in kinetics.groupby("track_id", sort=True):
        speeds = group.speed_mps.dropna()
        tracks[str(track)] = {
            "role": str(roles.loc[track]),
            "distance_m": float(group.cum_distance_m.max()),
            "top_speed_mps": _clean_num(speeds.max()) if len(speeds) else None,
            "mean_speed_mps": _clean_num(speeds.mean()) if len(speeds) else None,
            "observed_frames": int(observed.get(track, 0)),
            "top_speed_smoothed_mps": _clean_num(smooth[track])
            if track in smooth
            else None,
            "sprints": int(burst_counts.get(track, 0)),
        }

    series = position_series(clip)
    teams = {}
    for role in ("home", "away"):
        teams[role] = {
            "mean_width_m": _clean_num(series[f"{role}_width"].mean()),
            "mean_length_m": _clean_num(series[f"{role}_length"].mean()),
            "mean_area_m2": _clean_num(series[f"{role}_area"].mean()),
            "mean_spacing_index": _clean_num(series[f"{role}_spacing_index"].mean()),
            "mean_shell_depth_m": _clean_num(series[f"{role}_shell"].mean()),
            "mean_space_share": _clean_num(series[f"{role}_space"].mean()),
            "max_paint_touches": int(series[f"{role}_paint_count"].max())
            if series[f"{role}_paint_count"].notna().any()
            else None,
            "frames_measured": int(series[f"{role}_width"].notna().sum()),
        }

    directions = attack_directions(clip)
    direction_info = {
        **(directions or {}),
        "source": "metadata"
        if clip.meta.home_attacks
        else "inferred"
        if directions
        else None,
    }
    screens = screen_events(clip)
    spec = _spec(clip)
    ball_zones: dict[str, int] = {}
    if directions:
        known = owners.dropna()
        ball_df = _usable_rows(clip).loc[lambda d: d.role.eq("ball")].set_index("frame")
        for f, o_role in zip(known.frame, known.owner_role):
            if f in ball_df.index:
                side = "right" if directions[str(o_role)] > 0 else "left"
                row = ball_df.loc[f]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                zone = classify_shot_zone(float(row.x), float(row.y), side, spec)
                ball_zones[zone] = ball_zones.get(zone, 0) + 1

    return {
        "league": clip.meta.league,
        "possession_share": _share(owners),
        "pass_count": {
            role: int(v)
            for role, v in zip(("home", "away"), _pass_events(owners).sum(axis=0))
        },
        "mean_ball_pressure_m": _clean_num(series["pressure_m"].mean()),
        "screen_events": [
            {
                "screener_track_id": int(r.screener_track_id),
                "defender_track_id": int(r.defender_track_id),
                "start_frame": int(r.start_frame),
                "end_frame": int(r.end_frame),
            }
            for r in screens.itertuples(index=False)
        ],
        "ball_zone_frames": ball_zones,
        "tracks": tracks,
        "teams": teams,
        "attack_directions": direction_info,
    }
