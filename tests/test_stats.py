import json
import numpy as np
import pytest

from court_replay import stats
from court_replay.extract.court_model import get_court_spec
from court_replay.synthetic import synthetic_clip


def test_synthetic_summary_strict_json():
    clip = synthetic_clip(league="nba")
    result = stats.summary(clip)
    encoded = json.dumps(result, allow_nan=False)
    assert "NaN" not in encoded
    assert result["league"] == "nba"
    assert result["possession_share"]["home"] > 0.7
    assert result["pass_count"]["home"] >= 2
    assert result["teams"]["home"]["mean_spacing_index"] is not None
    assert result["mean_ball_pressure_m"] is not None
    assert len(result["screen_events"]) >= 1


def test_shot_zone_classification():
    spec = get_court_spec("nba")
    assert stats.classify_shot_zone(12.7, 0.0, "right", spec) == "Restricted Area"
    assert stats.classify_shot_zone(10.0, 0.5, "right", spec) == "Paint Non-RA"
    assert stats.classify_shot_zone(13.0, 7.0, "right", spec) == "Corner 3"
    assert stats.classify_shot_zone(4.5, 0.0, "right", spec) == "Above-the-Break 3"
    assert stats.classify_shot_zone(8.0, 3.0, "right", spec) == "Mid-Range"
    assert stats.classify_shot_zone(-3.0, 0.0, "right", spec) == "Backcourt"


def test_space_control_respects_visibility():
    clip = synthetic_clip()
    grid, shares = stats.space_control(clip, 100, cell_m=1.0)
    assert grid.ndim == 2
    assert pytest.approx(shares["home"] + shares["away"], abs=0.02) == 1.0
    # Unusable / out-of-range frame returns None
    assert stats.space_control(clip, 9999) is None


def test_ball_pressure_and_paint_touches():
    clip = synthetic_clip()
    bp = stats.ball_pressure(clip, 60)
    assert bp is not None
    assert bp["distance_m"] > 0
    # Around t=5.0s (frame 150), PG drives into right paint
    pt = stats.paint_touches(clip, 150, "home")
    assert pt is not None and pt["count"] >= 1
    assert pt["side"] == "right"


def test_cumulative_stats_shape():
    clip = synthetic_clip()
    shares, passes = stats.cumulative_team_stats(clip)
    assert shares.shape == (clip.meta.n_frames, 2)
    assert passes.shape == (clip.meta.n_frames, 2)
    assert passes[-1, 0] >= 2
