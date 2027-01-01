import json

from court_replay.cli import main


def test_cli_demo_stats_and_render(tmp_path, capsys):
    demo_dir = tmp_path / "demo"
    assert main(["demo", "--offline", "--no-view", "--league", "nba", "-o", str(demo_dir)]) == 0
    assert (demo_dir / "game.json").exists()
    assert (demo_dir / "frames.parquet").exists()

    assert main(["stats", str(demo_dir)]) == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["league"] == "nba"
    assert parsed["pass_count"]["home"] >= 2

    mp4 = tmp_path / "out.mp4"
    assert main([
        "render",
        str(demo_dir),
        "-o",
        str(mp4),
        "--size",
        "640x360",
        "--end",
        "0.4",
        "--trails",
        "--shape",
        "--control",
        "--lines",
        "--pressure",
        "--labels",
        "speed",
    ]) == 0
    assert mp4.exists() and mp4.stat().st_size > 2000
