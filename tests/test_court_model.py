import math
import pytest

from court_replay.extract.court_model import (
    COURT_PRESETS,
    get_court_spec,
    landmarks,
    paint_polygon,
    rim_position,
)


def test_nba_and_fiba_presets():
    nba = COURT_PRESETS["nba"]
    fiba = COURT_PRESETS["fiba"]
    assert nba.court_length == pytest.approx(28.65)
    assert nba.court_width == pytest.approx(15.24)
    assert fiba.court_length == pytest.approx(28.0)
    assert fiba.court_width == pytest.approx(15.0)
    assert nba.three_arc_radius > fiba.three_arc_radius


def test_landmarks_symmetry_and_radius():
    spec = get_court_spec("nba")
    pts = landmarks(spec.court_length, spec.court_width, "nba")
    assert pts["centre_spot"] == (0.0, 0.0)
    rx, ry = rim_position("right", spec)
    bx, by = pts["right_three_break_far"]
    assert math.hypot(bx - rx, by - ry) == pytest.approx(spec.three_arc_radius, abs=1e-6)
    assert pts["left_rim_ground_proj"][0] == pytest.approx(-rx)
    poly = paint_polygon("right", spec)
    assert poly.shape == (4, 2)
    assert poly[:, 0].max() == pytest.approx(spec.half_length)
