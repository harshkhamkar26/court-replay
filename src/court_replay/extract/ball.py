"""Maximum-confidence speed-constrained basketball path solver."""

import numpy as np
import pandas as pd

from .calibration import FrameMapping
from .court_model import get_court_spec, rim_position
from .homography import project

BALL_COLUMNS = ["frame", "x", "y", "observed", "confidence"]


def select_ball(
    dets: pd.DataFrame,
    mappings: list[FrameMapping],
    fps: float,
    max_speed: float = 28.0,
    bridge_s: float = 0.35,
) -> pd.DataFrame:
    league = str(dets.attrs.get("league", "nba"))
    spec = get_court_spec(
        league,
        dets.attrs.get("court_length"),
        dets.attrs.get("court_width"),
    )
    candidates = dets.loc[dets.cls.eq("ball")]
    by_frame = {int(f): g for f, g in candidates.groupby("frame")}
    rows, spans, current, prev_sid = [], [], [], None
    for f, m in enumerate(mappings):
        if not m.usable or m.H is None or (current and m.segment_id != prev_sid):
            if current:
                spans.append(current)
                current = []
        if m.usable and m.H is not None:
            current.append(f)
        prev_sid = m.segment_id
    if current:
        spans.append(current)

    spots = np.array(
        [rim_position("left", spec), (0.0, 0.0), rim_position("right", spec)],
        dtype=float,
    )
    for span in spans:
        points = []
        for f in span:
            g = by_frame.get(f)
            if g is None:
                continue
            xy = np.column_stack(((g.x1 + g.x2) / 2, (g.y1 + g.y2) / 2))
            court = project(mappings[f].H, xy)
            for (x, y), conf in zip(court, g.confidence):
                if (
                    np.isfinite([x, y]).all()
                    and abs(x) <= spec.half_length + 1.0
                    and abs(y) <= spec.half_width + 1.0
                ):
                    points.append((f, float(x), float(y), float(conf)))
        if not points:
            continue
        arr = np.array(points)
        stationary = np.zeros(len(arr), bool)
        for i, p in enumerate(arr):
            dt = np.abs(arr[:, 0] - p[0]) / fps
            dist = np.linalg.norm(arr[:, 1:3] - p[1:3], axis=1)
            support = arr[(dt <= 0.6) & (dist <= 0.5), 0]
            stationary[i] = (
                len(np.unique(support)) >= max(3, round(0.5 * fps))
                and np.ptp(support) / fps >= 0.8
            )
        # Suppress stationary false-positive detections pinned to rims or midcourt logo.
        keep = np.ones(len(arr), bool)
        for i, p in enumerate(arr):
            if np.linalg.norm(spots - p[1:3], axis=1).min() > 0.8:
                continue
            dt = np.abs(arr[:, 0] - p[0]) / fps
            dist = np.linalg.norm(arr[:, 1:3] - p[1:3], axis=1)
            moving = (dt > 0) & (dt <= bridge_s) & (dist > 0.3) & (dist <= max_speed * dt)
            keep[i] = moving.any() and not stationary[i]
        stationary = stationary[keep]
        points = [p for p, k in zip(points, keep) if k]
        if not points:
            continue
        arr = np.array(points)
        weight = arr[:, 3] * np.where(stationary, 0.05, 1.0)
        score, prev = weight.copy(), np.full(len(arr), -1, dtype=int)
        for i in range(1, len(arr)):
            dt = (arr[i, 0] - arr[:i, 0]) / fps
            dist = np.linalg.norm(arr[i, 1:3] - arr[:i, 1:3], axis=1)
            valid = (dt > 0) & (dist <= max_speed * dt)
            if valid.any():
                choices = np.flatnonzero(valid)
                reward = np.where(
                    dist[choices] / dt[choices] < 0.4, weight[i] * 0.05, weight[i]
                )
                totals = score[choices] + reward
                best = int(np.argmax(totals))
                if totals[best] > score[i]:
                    score[i] = totals[best]
                    prev[i] = choices[best]
        path, idx = [], int(np.argmax(score))
        while idx >= 0:
            path.append(points[idx])
            idx = prev[idx]
        path.reverse()
        for i, (f, x, y, c) in enumerate(path):
            if i:
                pf, px, py, _ = path[i - 1]
                if 1 < f - pf and (f - pf) / fps <= bridge_s + 1e-8:
                    for gap in range(pf + 1, f):
                        t = (gap - pf) / (f - pf)
                        rows.append(
                            (gap, (1 - t) * px + t * x, (1 - t) * py + t * y, True, 0.5)
                        )
            rows.append((f, x, y, True, c))
    result = pd.DataFrame(rows, columns=BALL_COLUMNS)
    result["frame"] = result.frame.astype("int64")
    result["observed"] = result.observed.astype(bool)
    return result.sort_values("frame").reset_index(drop=True)
