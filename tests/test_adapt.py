"""Tests for /adapt endpoint."""

from ai_module.api import app as app_module


def _client(monkeypatch):
    monkeypatch.setattr(app_module, "ensure_whisper_model_file", lambda: None)
    flask_app = app_module.create_app()
    return flask_app.test_client()


def test_adapt_blind_returns_voice_mode(monkeypatch):
    client = _client(monkeypatch)
    response = client.post("/adapt", json={"user_type": "blind"})

    assert response.status_code == 200
    assert response.get_json() == {"mode": "voice_mode"}


def test_adapt_invalid_user_type_returns_400(monkeypatch):
    client = _client(monkeypatch)
    response = client.post("/adapt", json={"user_type": "unknown"})

    assert response.status_code == 400
    assert "error" in response.get_json()
