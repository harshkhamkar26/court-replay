import pytest

from court_replay.export import render_video
from court_replay.renderer import RenderOptions
from court_replay.synthetic import synthetic_clip


def test_render_mp4_short_clip(tmp_path):
    clip = synthetic_clip()
    out = tmp_path / "demo.mp4"
    opts = RenderOptions(
        width=640,
        height=360,
        trails=True,
        shape=True,
        control=True,
        pressure=True,
        labels="speed",
    )
    result = render_video(clip, out, opts=opts, start_s=0.0, end_s=0.5)
    assert result == out
    assert out.exists()
    assert out.stat().st_size > 5000


def test_rejects_odd_dimensions(tmp_path):
    clip = synthetic_clip()
    with pytest.raises(ValueError):
        render_video(clip, tmp_path / "bad.mp4", opts=RenderOptions(width=641, height=360))
