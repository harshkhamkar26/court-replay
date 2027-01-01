import numpy as np
import pandas as pd
import pytest

from court_replay.extract import ExtractNotInstalled, require_extract
from court_replay.extract.ball import select_ball
from court_replay.extract.calibration import Calibration, FrameMapping, Keyframe, load_calibration, save_calibration
from court_replay.extract.cleanup import clean_tracks, stitch_tracks
from court_replay.extract.court_model import get_court_spec, landmarks
from court_replay.extract.homography import CalibrationError, fit_homography, project, visible_polygon
from court_replay.tracking import Segment


def test_homography_roundtrip_and_visible_polygon():
    spec = get_court_spec("nba")
    pts = landmarks(spec.court_length, spec.court_width, "nba")
    names = [
        "left_paint_top_right",
        "left_paint_bottom_right",
        "right_paint_top_left",
        "right_paint_bottom_left",
        "centre_spot",
        "halfcourt_near",
    ]
    court_pts = np.array([pts[n] for n in names], dtype=float)
    # Simple synthetic perspective-like camera mapping
    img_pts = np.column_stack((640 + court_pts[:, 0] * 35, 360 + court_pts[:, 1] * 30))
    fit = fit_homography(img_pts, court_pts)
    assert fit.n_inliers == len(names)
    assert fit.residual_m < 0.05
    recovered = project(fit.H, img_pts)
    np.testing.assert_allclose(recovered, court_pts, atol=1e-4)
    poly = visible_polygon(fit.H, 1280, 720, spec.court_length, spec.court_width)
    assert poly is not None and len(poly) >= 4


def test_homography_rejects_collinear():
    col = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=float)
    with pytest.raises(CalibrationError):
        fit_homography(col, col)


def test_calibration_save_load(tmp_path):
    cal = Calibration(
        video="game.mp4",
        fps=30.0,
        court_length=28.65,
        court_width=15.24,
        league="nba",
        keyframes=[Keyframe(0, {"centre_spot": (640.0, 360.0)}, ["centre_spot"])],
    )
    out = tmp_path / "cal.json"
    save_calibration(cal, out)
    loaded = load_calibration(out)
    assert loaded.league == "nba"
    assert loaded.keyframes[0].points["centre_spot"] == (640.0, 360.0)


def test_cleanup_and_stitch():
    pos = pd.DataFrame(
        [
            {"frame": 0, "track_id": 1, "x": 0.0, "y": 0.0, "confidence": 1.0, "segment_id": 0},
            {"frame": 1, "track_id": 1, "x": 0.1, "y": 0.0, "confidence": 1.0, "segment_id": 0},
            {"frame": 2, "track_id": 1, "x": 0.2, "y": 0.0, "confidence": 1.0, "segment_id": 0},
            {"frame": 5, "track_id": 2, "x": 0.5, "y": 0.0, "confidence": 1.0, "segment_id": 0},
            {"frame": 6, "track_id": 2, "x": 0.6, "y": 0.0, "confidence": 1.0, "segment_id": 0},
            {"frame": 7, "track_id": 2, "x": 0.7, "y": 0.0, "confidence": 1.0, "segment_id": 0},
        ]
    )
    roles = pd.DataFrame([{"track_id": 1, "role": "home"}, {"track_id": 2, "role": "home"}])
    stitched = stitch_tracks(pos, roles, fps=30.0)
    assert stitched["track_id"].nunique() == 1
    cleaned = clean_tracks(stitched, fps=30.0, segments=[Segment(0, 10, True)])
    assert cleaned["observed"].sum() == 6


def test_ball_solver_suppresses_stationary_rim_fp():
    H = np.diag([0.05, 0.05, 1.0])
    mappings = [FrameMapping(H, 0.1, True, 0) for _ in range(30)]
    dets = pd.DataFrame(
        [
            {"frame": f, "x1": -2, "y1": -2, "x2": 2, "y2": 2, "confidence": 0.9, "cls": "ball"}
            for f in range(30)
        ]
    )
    dets.attrs.update(league="nba", court_length=28.65, court_width=15.24)
    out = select_ball(dets, mappings, fps=30.0)
    assert out.empty
