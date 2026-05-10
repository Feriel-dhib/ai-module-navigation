"""Air-click gesture detection logic with motion tracking and idle state.

Améliorations par rapport à la version précédente :

* Filtre les landmarks invalides (0,0,0 = articulation manquée par le tracker
  côté client) pour éviter les faux pinchs.
* Distingue ``move`` (poignet qui bouge réellement) de ``idle`` (main visible
  mais immobile). ``idle`` doit être traité comme un no-op côté client.
* État maintenu par ``client_id`` (et fallback IP) pour que plusieurs
  appareils ne se polluent pas mutuellement.
* Renvoie un score de confiance ``[0, 1]`` pour permettre au client de
  filtrer les détections faibles.

Le format historique ``{"action": "click|hold|move"}`` reste compatible :
les anciens clients qui n'attendent que ``action`` continuent de fonctionner.
"""

from collections import deque
from math import sqrt
from threading import Lock
from time import monotonic
from typing import Any, Deque, Dict, Optional, Tuple

from ai_module.config.settings import (
    AIR_CLICK_SENSITIVITY_PROFILES,
    AIR_CLICK_THRESHOLD,
    AIR_CLIENT_TTL_REQUESTS,
    AIR_HISTORY_LEN,
    AIR_HOLD_FRAMES,
    AIR_MOVE_THRESHOLD,
    DWELL_DEFAULT_MS,
    DWELL_MAX_MS,
    DWELL_MIN_MS,
)


# Landmark id less than this magnitude (x and y both ~0) is considered invalid.
_LOW_CONFIDENCE_EPS = 1e-4


class _ClientState:
    """Per-client gesture state.

    Garde aussi l'état du **dwell** (sélection par maintien d'un index focalisé) :
    quand l'utilisateur maintient son focus sur le même item assez longtemps,
    on déclenche un événement `select` côté API.
    """

    __slots__ = (
        "stable_click_frames",
        "history",
        "frames_since_use",
        "dwell_focus_index",
        "dwell_started_at",
        "dwell_committed_index",
    )

    def __init__(self) -> None:
        self.stable_click_frames: int = 0
        self.history: Deque[Tuple[float, float]] = deque(maxlen=AIR_HISTORY_LEN)
        self.frames_since_use: int = 0
        self.dwell_focus_index: Optional[int] = None
        self.dwell_started_at: float = 0.0
        self.dwell_committed_index: Optional[int] = None


_states: Dict[str, _ClientState] = {}
_states_lock = Lock()


def _get_state(client_id: str) -> _ClientState:
    """Fetch or create the per-client state, with light TTL garbage collection."""
    with _states_lock:
        # Bump TTL for everyone, drop clients that have been silent for too long.
        stale = []
        for key, state in _states.items():
            state.frames_since_use += 1
            if state.frames_since_use > AIR_CLIENT_TTL_REQUESTS:
                stale.append(key)
        for key in stale:
            _states.pop(key, None)

        state = _states.get(client_id)
        if state is None:
            state = _ClientState()
            _states[client_id] = state
        state.frames_since_use = 0
        return state


def reset_state(client_id: Optional[str] = None) -> None:
    """Reset gesture state for one or all clients (test/debug helper)."""
    with _states_lock:
        if client_id is None:
            _states.clear()
        else:
            _states.pop(client_id, None)


def _get_point(landmarks: dict, key: str) -> Optional[dict]:
    """Read a landmark whether the client sends string or integer keys."""
    return landmarks.get(key) or landmarks.get(int(key))


def _is_valid(point: Optional[dict]) -> bool:
    """A landmark is valid if it has non-trivial x/y coordinates.

    Vision/MediaPipe trackers return zeros (or near-zero) for joints below the
    confidence threshold; treating them as a real pinch would spam clicks.
    """
    if not point:
        return False
    try:
        x = float(point.get("x", 0.0) or 0.0)
        y = float(point.get("y", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    return abs(x) > _LOW_CONFIDENCE_EPS or abs(y) > _LOW_CONFIDENCE_EPS


def _distance(point_a: dict, point_b: dict) -> float:
    """Euclidean distance between two normalized hand landmarks (x, y, z)."""
    return sqrt(
        (point_a["x"] - point_b["x"]) ** 2
        + (point_a["y"] - point_b["y"]) ** 2
        + (point_a.get("z", 0.0) - point_b.get("z", 0.0)) ** 2
    )


def _resolve_profile(name: Optional[str]) -> Dict[str, float]:
    """Return the threshold profile matching ``name`` (default = ``normal``)."""
    if isinstance(name, str):
        key = name.strip().lower()
        if key in AIR_CLICK_SENSITIVITY_PROFILES:
            return AIR_CLICK_SENSITIVITY_PROFILES[key]
    return AIR_CLICK_SENSITIVITY_PROFILES["normal"]


def detect_air_click(
    landmarks: dict,
    client_id: str = "default",
    sensitivity: Optional[str] = None,
) -> Dict[str, Any]:
    """Detect an air gesture from MediaPipe-style landmarks.

    Args:
        landmarks: Dict of normalized hand landmarks. Keys are MediaPipe ids
            as strings (or ints). Required: ``"4"`` (thumb tip) and ``"8"``
            (index tip). Optional: ``"0"`` (wrist) for motion classification.
        client_id: Stable identifier for the client/device. Two devices with
            different ids keep independent gesture states.
        sensitivity: ``"low"`` | ``"normal"`` | ``"high"`` — adapte les
            seuils aux capacités motrices de l'utilisateur. ``high`` accepte
            des gestes minimes (handicap moteur sévère), ``low`` exige des
            gestes amples (utilisateur peu précis).

    Returns:
        ``{"action": str, "confidence": float, "sensitivity": str}`` where
        ``action`` is one of ``"idle"``, ``"move"``, ``"click"``, ``"hold"``.

    Raises:
        ValueError: If ``landmarks`` is not a dict or required points are
            missing entirely.
    """
    if not isinstance(landmarks, dict):
        raise ValueError("Landmarks must be a dictionary.")

    profile = _resolve_profile(sensitivity)
    click_threshold = profile["click_threshold"]
    move_threshold = profile["move_threshold"]
    hold_frames = int(profile["hold_frames"])

    thumb_tip = _get_point(landmarks, "4")
    index_tip = _get_point(landmarks, "8")
    wrist = _get_point(landmarks, "0")

    if not thumb_tip or not index_tip:
        raise ValueError("Landmarks must include thumb tip (4) and index tip (8).")

    state = _get_state(client_id)

    sensitivity_label = (
        sensitivity.strip().lower()
        if isinstance(sensitivity, str)
        and sensitivity.strip().lower() in AIR_CLICK_SENSITIVITY_PROFILES
        else "normal"
    )

    # 1. Filter low-confidence frames: a tracker that returned (0,0) for the
    #    thumb or index tip should not be classified as a pinch.
    if not _is_valid(thumb_tip) or not _is_valid(index_tip):
        state.stable_click_frames = 0
        state.history.clear()
        return {
            "action": "idle",
            "confidence": 0.0,
            "sensitivity": sensitivity_label,
        }

    pinch_distance = _distance(thumb_tip, index_tip)

    # 2. Track wrist motion only if the wrist is valid; otherwise fall back to
    #    using thumb tip movement (still meaningful for click classification).
    motion = 0.0
    motion_anchor = wrist if _is_valid(wrist) else thumb_tip
    try:
        ax = float(motion_anchor["x"])
        ay = float(motion_anchor["y"])
    except (KeyError, TypeError, ValueError):
        ax = ay = 0.0
    if state.history:
        px, py = state.history[-1]
        motion = sqrt((ax - px) ** 2 + (ay - py) ** 2)
    state.history.append((ax, ay))

    pinching = pinch_distance < click_threshold
    moving = motion >= move_threshold

    # 3. Pinch → click / hold (with stability counter for hold).
    if pinching:
        state.stable_click_frames += 1
        if state.stable_click_frames >= hold_frames:
            confidence = min(state.stable_click_frames / (hold_frames * 2), 1.0)
            return {
                "action": "hold",
                "confidence": round(confidence, 3),
                "sensitivity": sensitivity_label,
            }
        confidence = max(0.0, 1.0 - pinch_distance / click_threshold)
        return {
            "action": "click",
            "confidence": round(confidence, 3),
            "sensitivity": sensitivity_label,
        }

    # 4. Open hand: reset click counter; classify motion vs idle.
    state.stable_click_frames = 0
    if moving:
        confidence = min(motion / (move_threshold * 4.0), 1.0)
        return {
            "action": "move",
            "confidence": round(confidence, 3),
            "sensitivity": sensitivity_label,
        }

    return {"action": "idle", "confidence": 0.0, "sensitivity": sensitivity_label}


def dwell_select(
    focus_index: int,
    client_id: str = "default",
    dwell_ms: int = DWELL_DEFAULT_MS,
) -> Dict[str, Any]:
    """Sélection par maintien (dwell) pour utilisateurs moteurs.

    L'idée : le client envoie périodiquement l'**index focalisé** (item sur
    lequel l'utilisateur s'attarde, par balayage automatique ou pointage).
    Ce service mesure depuis combien de temps l'index n'a pas changé. Quand
    la durée dépasse ``dwell_ms``, l'index est ``commit`` (sélectionné). Le
    client peut alors lancer l'action correspondante.

    Args:
        focus_index: Index actuel sous le focus (>= 0). -1 = aucun.
        client_id: identifiant stable du client/device.
        dwell_ms: durée de maintien requise (clampée entre ``DWELL_MIN_MS`` et
            ``DWELL_MAX_MS``).

    Returns:
        ``{
            "selected": bool,
            "selected_index": int|null,
            "elapsed_ms": int,
            "remaining_ms": int,
            "progress": float (0..1)
        }``
    """
    if not isinstance(focus_index, int):
        raise ValueError("Field 'focus_index' must be an integer (>= -1).")

    dwell_ms = max(DWELL_MIN_MS, min(int(dwell_ms or DWELL_DEFAULT_MS), DWELL_MAX_MS))
    state = _get_state(client_id)
    now = monotonic() * 1000.0

    # Aucune cible : on remet à zéro le suivi mais on ne dé-commit pas
    # immédiatement (utile pour permettre au client de relire le dernier
    # commit sur 1-2 cycles si besoin).
    if focus_index < 0:
        state.dwell_focus_index = None
        state.dwell_started_at = 0.0
        return {
            "selected": False,
            "selected_index": state.dwell_committed_index,
            "elapsed_ms": 0,
            "remaining_ms": dwell_ms,
            "progress": 0.0,
        }

    # Le focus a changé → on (re)démarre le timer.
    if state.dwell_focus_index != focus_index:
        state.dwell_focus_index = focus_index
        state.dwell_started_at = now
        return {
            "selected": False,
            "selected_index": None,
            "elapsed_ms": 0,
            "remaining_ms": dwell_ms,
            "progress": 0.0,
        }

    elapsed = max(0.0, now - state.dwell_started_at)

    # Maintien suffisant → sélection (un seul commit par focus continu).
    if elapsed >= dwell_ms and state.dwell_committed_index != focus_index:
        state.dwell_committed_index = focus_index
        return {
            "selected": True,
            "selected_index": focus_index,
            "elapsed_ms": int(elapsed),
            "remaining_ms": 0,
            "progress": 1.0,
        }

    progress = min(elapsed / dwell_ms, 1.0)
    return {
        "selected": False,
        "selected_index": None,
        "elapsed_ms": int(elapsed),
        "remaining_ms": max(0, int(dwell_ms - elapsed)),
        "progress": round(progress, 3),
    }


def reset_dwell(client_id: str = "default") -> None:
    """Force le reset du dwell pour un client donné (après une action)."""
    with _states_lock:
        state = _states.get(client_id)
        if state is None:
            return
        state.dwell_focus_index = None
        state.dwell_started_at = 0.0
        state.dwell_committed_index = None
