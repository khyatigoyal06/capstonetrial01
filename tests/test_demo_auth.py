import base64

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from api import main


def _basic_auth(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode()).decode()
    return f"Basic {token}"


def test_demo_auth_protects_http_routes_but_keeps_health_check(monkeypatch):
    monkeypatch.setattr(main, "DEMO_AUTH_ENABLED", True)
    monkeypatch.setattr(main, "DEMO_AUTH_USERNAME", "demo")
    monkeypatch.setattr(main, "DEMO_AUTH_PASSWORD", "sample-password")
    client = TestClient(main.app)

    denied = client.get("/api/analyses")
    assert denied.status_code == 401
    assert denied.headers["www-authenticate"].startswith("Basic ")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/analyses", auth=("demo", "wrong-password")).status_code == 401
    assert client.get("/api/analyses", auth=("demo", "sample-password")).status_code == 200


def test_demo_auth_protects_gaze_websocket(monkeypatch):
    class ReadyBackend:
        def warm_up(self):
            pass

    monkeypatch.setattr(main, "DEMO_AUTH_ENABLED", True)
    monkeypatch.setattr(main, "DEMO_AUTH_USERNAME", "demo")
    monkeypatch.setattr(main, "DEMO_AUTH_PASSWORD", "sample-password")
    monkeypatch.setattr(main, "get_gaze_backend", lambda: ReadyBackend())
    client = TestClient(main.app)

    try:
        with client.websocket_connect("/api/gaze/stream"):
            pass
    except WebSocketDisconnect as exc:
        assert exc.code == 1008
    else:
        raise AssertionError("Unauthenticated gaze WebSocket was accepted.")

    with client.websocket_connect(
        "/api/gaze/stream",
        headers={"authorization": _basic_auth("demo", "sample-password")},
    ) as websocket:
        assert websocket.receive_json()["stage"] == "loading_model"
