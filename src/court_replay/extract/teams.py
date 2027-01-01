"""CIELAB jersey clustering tuned for 5v5 basketball (10 players + 3 officials)."""

import cv2
import numpy as np
import pandas as pd

from ..tracking import DEFAULT_TEAM_COLOURS
from .calibration import court_mask
from .video import VideoReader


def track_colours(
    tracks: pd.DataFrame, reader: VideoReader, samples_per_track: int = 12
) -> pd.DataFrame:
    requests = {}
    for tid, g in tracks.groupby("track_id"):
        for i in np.unique(
            np.linspace(0, len(g) - 1, min(samples_per_track, len(g))).astype(int)
        ):
            row = g.iloc[i]
            requests.setdefault(int(row.frame), []).append((int(tid), row))
    samples = {int(t): [] for t in tracks.track_id.unique()}
    for f, image in reader:
        rows = requests.get(f)
        if rows is None:
            continue
        h, w = image.shape[:2]
        for tid, r in rows:
            bw, bh = r.x2 - r.x1, r.y2 - r.y1
            x1, x2 = max(0, int(r.x1 + 0.2 * bw)), min(w, int(np.ceil(r.x2 - 0.2 * bw)))
            y1, y2 = max(0, int(r.y1 + 0.18 * bh)), min(h, int(np.ceil(r.y1 + 0.55 * bh)))
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            keep = court_mask(crop) == 0
            if keep.sum() < 2:
                continue
            lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
            samples[tid].append(np.median(lab[keep], axis=0))
    return pd.DataFrame(
        [(t, *np.median(s, axis=0)) for t, s in samples.items() if s],
        columns=["track_id", "L", "a", "b"],
    )


def _hex(lab) -> str:
    rgb = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_LAB2RGB)[0, 0]
    return "#" + "".join(
        f"{v:02X}" for v in np.clip(np.rint(rgb * 255), 0, 255).astype(int)
    )


def assign_roles(
    colours: pd.DataFrame,
    positions: pd.DataFrame,
    court_length: float = 28.65,
    court_width: float = 15.24,
) -> tuple[pd.DataFrame, dict]:
    from sklearn.cluster import KMeans

    defaults = {
        "home_colour": DEFAULT_TEAM_COLOURS["home"],
        "away_colour": DEFAULT_TEAM_COLOURS["away"],
    }
    med = positions.groupby("track_id")[["x", "y"]].median()
    outside = (positions.x.abs() > court_length / 2) | (positions.y.abs() > court_width / 2)
    fraction = outside.groupby(positions.track_id).mean()
    allowed = med.index[
        (med.x.abs() <= court_length / 2 + 0.5)
        & (med.y.abs() <= court_width / 2 + 0.5)
        & (fraction <= 0.5)
    ]
    c = (
        colours.loc[colours.track_id.isin(allowed)]
        .dropna(subset=["L", "a", "b"])
        .drop_duplicates("track_id")
    )
    result = pd.DataFrame({"track_id": allowed, "role": "unknown"})
    # Smaller 5v5 basketball floor: >= 3 per team, >= 6 tracks total.
    if len(allowed) < 6 or len(c) < 6:
        return result, defaults
    features = c[["L", "a", "b"]].to_numpy()
    if len(np.unique(features, axis=0)) < 2:
        return result, defaults
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(features)
    centres = km.cluster_centers_
    support = np.bincount(km.labels_, minlength=2)
    if support.min() < 3 or np.linalg.norm(centres[0] - centres[1]) < 10:
        return result, defaults
    labels = pd.Series(km.labels_, index=c.track_id)
    dist = np.linalg.norm(features - centres[km.labels_], axis=1)
    spread = np.array([np.median(dist[km.labels_ == i]) for i in range(2)])
    threshold = np.maximum(15.0, 4.0 * spread)
    distances = np.linalg.norm(features[:, None, :] - centres[None, :, :], axis=2)
    outlier = pd.Series((distances > threshold[None, :]).all(axis=1), index=c.track_id)
    home = 0
    assigned = {int(t): "home" if label == home else "away" for t, label in labels.items()}
    classes = (
        positions.groupby("track_id").cls.agg(lambda v: v.mode().iloc[0])
        if "cls" in positions
        else pd.Series(dtype=str)
    )
    for tid in labels.index:
        if classes.get(tid, "person") == "referee" or outlier[tid]:
            assigned[int(tid)] = "referee"
    result["role"] = result.track_id.map(assigned).fillna("unknown")
    return result, {
        "home_colour": _hex(centres[home]),
        "away_colour": _hex(centres[1 - home]),
    }
