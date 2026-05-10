"""Tests for /health endpoint."""

from ai_module.api import app as app_module


def test_health_returns_readiness_metadata(monkeypatch):
    """Health endpoint should return service readiness fields."""
    monkeypatch.setattr(app_module, "ensure_whisper_model_file", lambda: None)
    flask_app = app_module.create_app()
    client = flask_app.test_client()

    response = client.get("/health")
    payload = response.get_json()

    assert response.status_code == 200
    assert payload["status"] == "ok"
    assert isinstance(payload["whisper_loaded"], bool)
    assert payload["whisper_model"] == "base"
    assert payload["whisper_languages"] == ["ar", "en", "fr"]
    assert payload["tts_engine"] == "pyttsx3"
    assert payload["air_click_loaded"] is True
    assert payload["api_key_required"] is False
