import os

from court_replay.renderer import RenderOptions
from court_replay.synthetic import synthetic_clip
from court_replay.viewer import run_viewer


def test_viewer_smoke_headless(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    clip = synthetic_clip()
    run_viewer(clip, RenderOptions(width=640, height=360, trails=True), max_frames=2)
