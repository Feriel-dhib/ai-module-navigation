"""Tests for the multi-language voice intent router and HTTP endpoints."""

from ai_module.api import app as app_module
from ai_module.core.voice_intent import (
    default_blind_commands,
    match_intent,
    normalize_text,
    screen_summary,
)


def _client(monkeypatch):
    monkeypatch.setattr(app_module, "ensure_whisper_model_file", lambda: None)
    flask_app = app_module.create_app()
    return flask_app.test_client()


# ---------------------------------------------------------------------------
# Pure router
# ---------------------------------------------------------------------------


def test_normalize_strips_french_diacritics():
    assert normalize_text("Santé") == "sante"
    assert normalize_text("Médecin") == "medecin"


def test_normalize_strips_arabic_harakat():
    # "الصِحَّة" with harakat → "الصحة" (lowercase pass is a no-op for arabic).
    assert normalize_text("الصِحَّة") == "الصحة"


def test_match_intent_picks_exact_keyword():
    commands = [
        {"id": "home", "keywords": ["accueil", "home"]},
        {"id": "health", "keywords": ["sante", "santé"]},
    ]
    result = match_intent("santé", commands)
    assert result["match"] == "health"
    assert result["score"] >= 0.9


def test_match_intent_handles_phrase_in_speech():
    commands = [
        {"id": "transport_request", "keywords": ["nouvelle demande transport"]},
        {"id": "home", "keywords": ["accueil"]},
    ]
    result = match_intent(
        "je voudrais faire une nouvelle demande transport s'il te plaît",
        commands,
    )
    assert result["match"] == "transport_request"
    assert 0.4 <= result["score"] <= 1.0


def test_match_intent_returns_no_match_when_far():
    commands = [
        {"id": "home", "keywords": ["accueil"]},
    ]
    result = match_intent("la météo demain à tunis", commands)
    assert result["match"] is None
    assert result["score"] < 0.4


def test_match_intent_works_with_arabic():
    commands = [
        {"id": "health", "keywords": ["sante", "santé", "الصحة"]},
    ]
    result = match_intent("أريد الذهاب إلى الصحة", commands)
    assert result["match"] == "health"
    assert result["score"] > 0.4


def test_default_catalog_has_minimum_commands():
    catalog = default_blind_commands()
    ids = {entry["id"] for entry in catalog}
    assert {"home", "health", "transport", "sos", "read_screen"}.issubset(ids)


# ---------------------------------------------------------------------------
# /intent endpoint
# ---------------------------------------------------------------------------


def test_intent_endpoint_default_catalog(monkeypatch):
    client = _client(monkeypatch)
    resp = client.post("/intent", json={"text": "ouvrir l'accueil"})
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["match"] == "home"
    assert payload["score"] >= 0.5


def test_intent_endpoint_custom_catalog(monkeypatch):
    client = _client(monkeypatch)
    resp = client.post(
        "/intent",
        json={
            "text": "Je veux ouvrir mon profil",
            "commands": [
                {"id": "profile", "keywords": ["profil", "compte"]},
                {"id": "sos", "keywords": ["sos", "urgence"]},
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.get_json()["match"] == "profile"


def test_intent_endpoint_rejects_empty_text(monkeypatch):
    client = _client(monkeypatch)
    resp = client.post("/intent", json={"text": "   "})
    assert resp.status_code == 400


def test_intent_endpoint_rejects_invalid_commands(monkeypatch):
    client = _client(monkeypatch)
    resp = client.post(
        "/intent", json={"text": "accueil", "commands": "should be a list"}
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# /screen-summary endpoint and helper
# ---------------------------------------------------------------------------


def test_screen_summary_helper_renders_buttons():
    summary = screen_summary(
        "Mode vocal",
        [
            {"label": "Accueil", "hint": "Page principale"},
            {"label": "SOS", "hint": "Appel d'urgence"},
        ],
    )
    assert "Mode vocal" in summary
    assert "Accueil" in summary
    assert "SOS" in summary


def test_screen_summary_helper_handles_empty_items():
    summary = screen_summary("Mode vocal", [])
    assert "Aucun bouton" in summary


def test_screen_summary_endpoint(monkeypatch):
    client = _client(monkeypatch)
    resp = client.post(
        "/screen-summary",
        json={
            "title": "Mode vocal",
            "items": [
                {"label": "Accueil", "hint": "Tableau de bord"},
                {"label": "Notifications"},
            ],
        },
    )
    assert resp.status_code == 200
    summary = resp.get_json()["summary"]
    assert "Accueil" in summary
    assert "Notifications" in summary


def test_screen_summary_endpoint_invalid_items(monkeypatch):
    client = _client(monkeypatch)
    resp = client.post("/screen-summary", json={"items": "oops"})
    assert resp.status_code == 400
