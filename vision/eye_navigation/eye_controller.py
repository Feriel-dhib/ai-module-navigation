"""High-level eye navigation controller: gaze + blink -> action."""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from ai_module.vision.eye_navigation.blink_detector import BlinkDetector
from ai_module.vision.eye_navigation.eye_tracker import EyeTracker


class _ClientEyeState:
    """Per-client smoothing and blink state."""

    __slots__ = ("x_history", "y_history", "blink_detector")

    def __init__(self, history_len: int = 5) -> None:
        self.x_history: Deque[float] = deque(maxlen=history_len)
        self.y_history: Deque[float] = deque(maxlen=history_len)
        self.blink_detector = BlinkDetector()


_states: Dict[str, _ClientEyeState] = {}
_states_lock = Lock()
_tracker: Optional[EyeTracker] = None
_tracker_lock = Lock()


def _get_tracker() -> EyeTracker:
    global _tracker
    if _tracker is None:
        with _tracker_lock:
            if _tracker is None:
                _tracker = EyeTracker()
    return _tracker


def _get_state(client_id: str) -> _ClientEyeState:
    with _states_lock:
        state = _states.get(client_id)
        if state is None:
            state = _ClientEyeState()
            _states[client_id] = state
        return state


def reset_eye_navigation(client_id: Optional[str] = None) -> None:
    """Reset state for one client or all clients."""
    with _states_lock:
        if client_id is None:
            _states.clear()
            return
        _states.pop(client_id, None)


def _decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode incoming encoded image bytes into OpenCV BGR frame."""
    if not image_bytes:
        raise ValueError("Frame payload is empty.")
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Unable to decode frame.")
    return frame


def _gaze_to_action(x_ratio: float, y_ratio: float) -> str:
    """Map normalized gaze position to navigation direction."""
    left_thr = 0.38
    right_thr = 0.62
    up_thr = 0.38
    down_thr = 0.62

    if x_ratio < left_thr:
        return "move_left"
    if x_ratio > right_thr:
        return "move_right"
    if y_ratio < up_thr:
        return "move_up"
    if y_ratio > down_thr:
        return "move_down"
    return "idle"


def process_eye_navigation(image_bytes: bytes, client_id: str = "default") -> str:
    """Process one frame and return eye navigation action string."""
    frame = _decode_image(image_bytes)
    features = _get_tracker().analyze_frame(frame)
    if not features.face_found:
        return "idle"

    state = _get_state(client_id)
    blink_state = state.blink_detector.update(features.left_ear, features.right_ear)
    if blink_state.clicked:
        return "click"

    ratios = [r for r in (features.left_ratio, features.right_ratio) if r is not None]
    if not ratios:
        return "idle"

    x_ratio = sum(r[0] for r in ratios) / len(ratios)
    y_ratio = sum(r[1] for r in ratios) / len(ratios)

    state.x_history.append(x_ratio)
    state.y_history.append(y_ratio)
    smooth_x = sum(state.x_history) / len(state.x_history)
    smooth_y = sum(state.y_history) / len(state.y_history)

    return _gaze_to_action(smooth_x, smooth_y)
