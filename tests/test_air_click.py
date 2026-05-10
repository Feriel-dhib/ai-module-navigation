"""Tests for /air-click endpoint and the underlying classifier."""

from ai_module.api import app as app_module
from ai_module.vision.air_click import air_click as air_click_module


def _client(monkeypatch):
    monkeypatch.setattr(app_module, "ensure_whisper_model_file", lambda: None)
    flask_app = app_module.create_app()
    return flask_app.test_client()


def _open_hand(client_pos=(0.5, 0.5)):
    """Return a landmarks dict with a wide-open hand at the given wrist pos."""
    cx, cy = client_pos
    return {
        "0": {"x": cx, "y": cy, "z": 0.0},
        "4": {"x": cx + 0.10, "y": cy - 0.10, "z": 0.0},
        "8": {"x": cx - 0.10, "y": cy - 0.10, "z": 0.0},
    }


def _pinch(client_pos=(0.5, 0.5)):
    """Return landmarks with thumb and index tips touching."""
    cx, cy = client_pos
    return {
        "0": {"x": cx, "y": cy, "z": 0.0},
        "4": {"x": cx + 0.005, "y": cy + 0.005, "z": 0.0},
        "8": {"x": cx, "y": cy, "z": 0.0},
    }


def setup_function(_):
    air_click_module.reset_state()


# ---------------------------------------------------------------------------
# Pure classifier
# ---------------------------------------------------------------------------


def test_idle_when_hand_is_still():
    air_click_module.reset_state("solo")
    # Send the same open-hand frame twice: motion stays under threshold → idle.
    first = air_click_module.detect_air_click(_open_hand(), client_id="solo")
    second = air_click_module.detect_air_click(_open_hand(), client_id="solo")
    assert first["action"] == "idle"
    assert second["action"] == "idle"
    assert second["confidence"] == 0.0


def test_move_when_wrist_actually_moves():
    air_click_module.reset_state("mover")
    air_click_module.detect_air_click(_open_hand((0.5, 0.5)), client_id="mover")
    res = air_click_module.detect_air_click(
        _open_hand((0.55, 0.55)), client_id="mover"
    )
    assert res["action"] == "move"
    assert 0.0 < res["confidence"] <= 1.0


def test_click_when_pinching():
    air_click_module.reset_state("clicker")
    res = air_click_module.detect_air_click(_pinch(), client_id="clicker")
    assert res["action"] == "click"
    assert res["confidence"] > 0.0


def test_hold_after_sustained_pinch():
    air_click_module.reset_state("holder")
    last = None
    for _ in range(20):
        last = air_click_module.detect_air_click(_pinch(), client_id="holder")
    assert last is not None
    assert last["action"] == "hold"


def test_invalid_landmarks_return_idle_not_click():
    """Zero-coordinate joints must not be interpreted as a perfect pinch."""
    air_click_module.reset_state("zero")
    landmarks = {
        "0": {"x": 0.0, "y": 0.0, "z": 0.0},
        "4": {"x": 0.0, "y": 0.0, "z": 0.0},
        "8": {"x": 0.0, "y": 0.0, "z": 0.0},
    }
    res = air_click_module.detect_air_click(landmarks, client_id="zero")
    assert res["action"] == "idle"


def test_clients_have_independent_state():
    """A pinch on client A should not affect client B's stability counter."""
    air_click_module.reset_state()
    for _ in range(AIR_HOLD_FRAMES_OK := 8):
        air_click_module.detect_air_click(_pinch(), client_id="alice")
    bob = air_click_module.detect_air_click(_pinch(), client_id="bob")
    assert bob["action"] == "click"  # Bob is on his very first frame.


# ---------------------------------------------------------------------------
# HTTP endpoint
# ---------------------------------------------------------------------------


def test_air_click_endpoint_returns_action_and_confidence(monkeypatch):
    air_click_module.reset_state()
    client = _client(monkeypatch)
    resp = client.post(
        "/air-click",
        json={"landmarks": _pinch(), "client_id": "endpoint-1"},
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["action"] in {"click", "hold"}
    assert "confidence" in payload


def test_air_click_endpoint_missing_landmarks_returns_400(monkeypatch):
    air_click_module.reset_state()
    client = _client(monkeypatch)
    resp = client.post("/air-click", json={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_air_click_endpoint_missing_required_points_returns_400(monkeypatch):
    air_click_module.reset_state()
    client = _client(monkeypatch)
    resp = client.post(
        "/air-click",
        json={"landmarks": {"0": {"x": 0.5, "y": 0.5, "z": 0.0}}},
    )
    assert resp.status_code == 400
