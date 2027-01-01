"""MIT supervision ByteTrack tracker reset cleanly at every shot cut."""

import pandas as pd

from ..tracking import Segment
from .detect import DET_COLUMNS


def track_people(
    dets: pd.DataFrame, fps: float, segments: list[Segment]
) -> pd.DataFrame:
    import supervision as sv

    people = dets.loc[dets.cls.ne("ball")]
    groups = {int(f): g for f, g in people.groupby("frame")}
    empty = people.iloc[:0]
    rows, next_id = [], 1
    classes = {"person": 0, "referee": 1}
    for segment in segments:
        if not segment.usable:
            continue
        tracker = sv.ByteTrack(
            frame_rate=max(1, round(fps)),
            track_activation_threshold=0.25,
            lost_track_buffer=max(1, round(fps * 1.2)),
            minimum_matching_threshold=0.78,
        )
        identities = {}
        for frame in range(segment.start_frame, segment.end_frame + 1):
            group = groups.get(frame, empty)
            detected = sv.Detections(
                xyxy=group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float).reshape(-1, 4),
                confidence=group.confidence.to_numpy(dtype=float),
                class_id=group.cls.map(classes).fillna(0).to_numpy(dtype=int),
            )
            tracked = tracker.update_with_detections(detected)
            for i in range(len(tracked)):
                old = int(tracked.tracker_id[i])
                if old not in identities:
                    identities[old] = next_id
                    next_id += 1
                rows.append(
                    (
                        frame,
                        *tracked.xyxy[i],
                        float(tracked.confidence[i]),
                        ("person", "referee")[int(tracked.class_id[i])],
                        identities[old],
                    )
                )
    result = pd.DataFrame(rows, columns=DET_COLUMNS + ["track_id"])
    result["track_id"] = result.track_id.astype("int64")
    return result
