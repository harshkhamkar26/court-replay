import pytest

from court_replay.synthetic import synthetic_clip


@pytest.mark.parametrize("league", ["nba", "fiba"])
def test_synthetic_clip_contract(league):
    clip = synthetic_clip(league=league)
    assert clip.meta.league == league
    assert clip.meta.n_frames == 300
    assert clip.meta.home_attacks == "right"
    roles = clip.frames.groupby("role")["track_id"].nunique().to_dict()
    assert roles["home"] == 5
    assert roles["away"] == 5
    assert roles["referee"] == 1
    assert roles["ball"] == 1
    assert (clip.frames["x"].abs() <= clip.meta.court_length / 2 + 0.1).all()
    assert (clip.frames["y"].abs() <= clip.meta.court_width / 2 + 0.1).all()
