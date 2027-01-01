import time
import numpy as np
import pytest

from court_replay.renderer import Renderer, RenderOptions
from court_replay.synthetic import synthetic_clip


def test_renderer_overlays_and_frame_budget():
    clip = synthetic_clip(league="nba")
    renderer = Renderer(clip)
    opts = RenderOptions(
        width=1920,
        height=1080,
        trails=True,
        shape=True,
        control=True,
        lines=True,
        pressure=True,
        heatmap="home",
        labels="speed",
        selected_track=1,
    )
    # Warm-up frame
    img = renderer.frame_image(90, opts)
    assert img.shape == (1080, 1920, 3)
    assert img.dtype == np.uint8
    assert img.std() > 10

    t0 = time.perf_counter()
    for f in (95, 100, 105):
        renderer.frame_image(f, opts)
    avg_ms = (time.perf_counter() - t0) * 1000 / 3
    assert avg_ms < 300.0  # Software CPU Skia with all overlays at 1080p
    # Corner arena background (#0B1117) must be cool navy (B > R), guarding RGB order
    assert int(img[5, 5, 2]) > int(img[5, 5, 0])


def test_renderer_fiba_and_selected_heatmap():
    clip = synthetic_clip(league="fiba")
    renderer = Renderer(clip)
    opts = RenderOptions(
        width=1280,
        height=720,
        heatmap="selected",
        selected_track=5,
        compact_hud=True,
    )
    img = renderer.frame_image(120, opts)
    assert img.shape == (720, 1280, 3)
    px, py = renderer.court_to_px(0.0, 0.0, opts)
    assert 0 < px < 1280 and 0 < py < 720
    assert renderer.track_at_px(120, *renderer.court_to_px(
        float(clip.at(120).iloc[0].x), float(clip.at(120).iloc[0].y), opts
    ), opts) is not None
