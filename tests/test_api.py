from fastapi.testclient import TestClient

from ai_template.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_echo_arabic():
    r = client.post("/echo", json={"text": "مرحبا"})
    assert r.status_code == 200
    assert r.json()["length"] == 5


def test_echo_validation():
    assert client.post("/echo", json={}).status_code == 422
