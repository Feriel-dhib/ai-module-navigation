"""Tests for optional MA3AK_API_KEY authentication."""

from ai_module.api import app as app_module


def _client(monkeypatch, *, api_key: str = ""):
    monkeypatch.setattr(app_module, "ensure_whisper_model_file", lambda: None)
    monkeypatch.setattr(app_module, "API_KEY", api_key)
    flask_app = app_module.create_app()
    return flask_app.test_client()


def test_health_public_when_api_key_configured(monkeypatch):
    client = _client(monkeypatch, api_key="secret-key-for-tests")
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["api_key_required"] is True


def test_health_shows_no_key_required_when_unconfigured(monkeypatch):
    client = _client(monkeypatch, api_key="")
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["api_key_required"] is False


def test_protected_route_401_without_key(monkeypatch):
    client = _client(monkeypatch, api_key="secret-key-for-tests")
    resp = client.post("/adapt", json={"user_type": "blind"})
    assert resp.status_code == 401
    assert "API key" in resp.get_json().get("error", "")


def test_protected_route_ok_with_x_api_key_header(monkeypatch):
    client = _client(monkeypatch, api_key="secret-key-for-tests")
    resp = client.post(
        "/adapt",
        json={"user_type": "blind"},
        headers={"X-API-Key": "secret-key-for-tests"},
    )
    assert resp.status_code == 200
    assert resp.get_json()["mode"] == "voice_mode"


def test_protected_route_ok_with_authorization_bearer(monkeypatch):
    client = _client(monkeypatch, api_key="secret-key-for-tests")
    resp = client.post(
        "/adapt",
        json={"user_type": "blind"},
        headers={"Authorization": "Bearer secret-key-for-tests"},
    )
    assert resp.status_code == 200


def test_wrong_key_returns_401(monkeypatch):
    client = _client(monkeypatch, api_key="correct")
    resp = client.post(
        "/adapt",
        json={"user_type": "blind"},
        headers={"X-API-Key": "wrong"},
    )
    assert resp.status_code == 401

