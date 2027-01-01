import pytest
from court_replay.playback import Playback


def test_playback_controls():
    pb = Playback(100, 25.0)
    assert pb.frame == 0
    pb.tick(1.0)
    assert pb.frame == 25
    pb.seek(-2.0)
    assert pb.frame == 0
    pb.faster()
    assert pb.speed == 2.0
    pb.slower()
    assert pb.speed == 1.0
    pb.set_speed(4.0)
    assert pb.speed == 4.0
    pb.toggle_pause()
    assert pb.paused
    pb.restart()
    assert pb.frame == 0 and not pb.paused
    with pytest.raises(ValueError):
        pb.set_speed(3.0)
