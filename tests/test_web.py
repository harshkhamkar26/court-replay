from fastapi.testclient import TestClient

from court_replay.web import app


def test_web_routes():
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "court-replay Studio" in r.text

    d = client.get("/api/data?league=nba")
    assert d.status_code == 200
    payload = d.json()
    assert payload["meta"]["league"] == "nba"
    assert len(payload["frames"]) == 300
    assert payload["summary"]["pass_count"]["home"] >= 2

    df = client.get("/api/data?league=fiba")
    assert df.status_code == 200
    assert df.json()["spec"]["court_length"] == 28.0

    img = client.get("/api/frame?league=nba&frame=155")
    assert img.status_code == 200
    assert img.headers["content-type"] == "image/png"
    assert len(img.content) > 10000
