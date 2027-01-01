import json
import pandas as pd

from court_replay.importers import import_sportvu_json, import_tracking_table


def test_import_csv_in_feet_from_corner(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(
        [
            {"frame": 10, "track_id": 1, "role": "home", "x": 47.0, "y": 25.0},
            {"frame": 10, "track_id": 0, "role": "ball", "x": 47.0, "y": 25.0},
        ]
    ).to_csv(csv_path, index=False)
    clip = import_tracking_table(csv_path, units="ft", origin="corner")
    assert clip.meta.n_frames == 1
    assert abs(float(clip.frames.iloc[0]["x"])) < 0.05
    assert abs(float(clip.frames.iloc[0]["y"])) < 0.05


def test_import_sportvu_json(tmp_path):
    data = {
        "events": [
            {
                "eventId": "42",
                "home": {"teamid": 1, "name": "BOS"},
                "visitor": {"teamid": 2, "name": "LAL"},
                "moments": [
                    [1, 700, 720.0, 24.0, None, [[-1, -1, 47.0, 25.0, 3.0], [1, 10, 50.0, 25.0, 0.0], [2, 20, 44.0, 25.0, 0.0]]]
                ],
            }
        ]
    }
    path = tmp_path / "sv.json"
    path.write_text(json.dumps(data))
    clip = import_sportvu_json(path)
    assert clip.meta.home.name == "BOS"
    assert clip.meta.away.name == "LAL"
    assert set(clip.frames["role"]) == {"ball", "home", "away"}
