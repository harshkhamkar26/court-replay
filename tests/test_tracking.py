import numpy as np
import pandas as pd
import pytest

from court_replay.tracking import (
    Clip,
    GameMeta,
    Segment,
    TeamMeta,
    TrackingFormatError,
    cache_dir,
    load_clip,
    save_clip,
)


def _sample_clip(n_frames=5, view=None):
    rows = [
        (f, f / 30.0, 1, "home", float(f), 0.0, True, 1.0) for f in range(n_frames)
    ]
    df = pd.DataFrame(
        rows,
        columns=["frame", "t", "track_id", "role", "x", "y", "observed", "confidence"],
    )
    meta = GameMeta(
        fps=30.0,
        home=TeamMeta("Home", "#E63946"),
        away=TeamMeta("Away", "#2A6FDB"),
        source="unit test",
        n_frames=n_frames,
        segments=[Segment(0, n_frames - 1, True)],
    )
    return Clip(meta, df, view=view)


def test_save_and_load_roundtrip(tmp_path):
    clip = _sample_clip()
    save_clip(clip, tmp_path / "clip")
    loaded = load_clip(tmp_path / "clip")
    assert (tmp_path / "clip" / "game.json").exists()
    assert loaded.meta.league == "nba"
    assert loaded.meta.court_length == 28.65
    assert len(loaded.frames) == 5
    assert loaded.usable(2)


def test_rejects_bad_colour_and_duplicate():
    clip = _sample_clip()
    with pytest.raises(TrackingFormatError):
        bad = GameMeta(
            fps=30.0,
            home=TeamMeta("Home", "red"),
            away=TeamMeta("Away", "#2A6FDB"),
            source="t",
            n_frames=5,
            segments=[],
        )
        Clip(bad, clip.frames)
    dup = pd.concat([clip.frames, clip.frames.iloc[[0]]], ignore_index=True)
    with pytest.raises(TrackingFormatError):
        Clip(clip.meta, dup)


def test_rejects_invalid_league():
    clip = _sample_clip()
    clip.meta.league = "ncaa"
    with pytest.raises(TrackingFormatError):
        Clip(clip.meta, clip.frames)


def test_view_polygon_validation():
    poly = np.array([-10, -5, 10, -5, 10, 5, -10, 5], dtype="float32")
    view = pd.DataFrame({"frame": [0, 1], "polygon": [poly, poly]})
    clip = _sample_clip(view=view)
    assert clip.visible_polygon(0).shape == (4, 2)
    assert clip.visible_polygon(2) is None


def test_cache_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("COURT_REPLAY_CACHE", str(tmp_path / "cache"))
    assert cache_dir() == (tmp_path / "cache").resolve()
