"""Rule-based sign language gesture predictor using MediaPipe Hands.

Recognises a small vocabulary of static hand poses (ASL-inspired) from a
single image frame.  The classifier is intentionally lightweight so it can
run on Render's free tier without a GPU or large model file.

Extend ``_GESTURE_RULES`` to add more signs.
"""

from __future__ import annotations

import logging
import math
from threading import Lock
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger(__name__)

_hands: Optional[mp.solutions.hands.Hands] = None
_hands_lock = Lock()


def _get_hands() -> mp.solutions.hands.Hands:
    global _hands
    if _hands is None:
        with _hands_lock:
            if _hands is None:
                _hands = mp.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=1,
                    min_detection_confidence=0.6,
                    min_tracking_confidence=0.5,
                )
    return _hands


def _decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("Image payload is empty.")
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Unable to decode image.")
    return frame


def _distance(a, b) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _finger_is_extended(landmarks, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    """A finger is considered extended when the tip is farther from the wrist
    than the PIP joint, and the tip-to-MCP distance exceeds PIP-to-MCP."""
    wrist = landmarks[0]
    tip = landmarks[tip_idx]
    pip_ = landmarks[pip_idx]
    mcp = landmarks[mcp_idx]
    return _distance(tip, wrist) > _distance(pip_, wrist) and _distance(tip, mcp) > _distance(pip_, mcp)


def _thumb_is_extended(landmarks) -> bool:
    tip = landmarks[4]
    ip = landmarks[3]
    mcp = landmarks[2]
    wrist = landmarks[0]
    return _distance(tip, wrist) > _distance(ip, wrist) and _distance(tip, mcp) > _distance(ip, mcp)


def _classify_gesture(landmarks) -> tuple[str, float]:
    """Return (label, confidence) for a detected hand pose."""
    thumb = _thumb_is_extended(landmarks)
    index = _finger_is_extended(landmarks, 8, 6, 5)
    middle = _finger_is_extended(landmarks, 12, 10, 9)
    ring = _finger_is_extended(landmarks, 16, 14, 13)
    pinky = _finger_is_extended(landmarks, 20, 18, 17)

    extended = [thumb, index, middle, ring, pinky]
    count = sum(extended)

    if count == 5:
        return "open_hand", 0.85
    if count == 0:
        return "fist", 0.85
    if index and not middle and not ring and not pinky:
        if thumb:
            return "pointing", 0.80
        return "one", 0.80
    if index and middle and not ring and not pinky:
        return "peace", 0.82
    if thumb and not index and not middle and not ring and not pinky:
        return "thumbs_up", 0.84
    if thumb and pinky and not index and not middle and not ring:
        return "call_me", 0.78
    if index and middle and ring and not pinky:
        return "three", 0.75
    if index and middle and ring and pinky and not thumb:
        return "four", 0.75

    return "unknown", 0.30


def predict_sign(image_bytes: bytes) -> dict:
    """Predict a sign-language gesture from an image.

    Returns ``{"gesture": str, "confidence": float, "landmarks_detected": bool}``.
    """
    frame = _decode_image(image_bytes)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = _get_hands().process(rgb)

    if not results.multi_hand_landmarks:
        return {
            "gesture": None,
            "confidence": 0.0,
            "landmarks_detected": False,
        }

    landmarks = results.multi_hand_landmarks[0].landmark
    gesture, confidence = _classify_gesture(landmarks)

    return {
        "gesture": gesture,
        "confidence": round(confidence, 4),
        "landmarks_detected": True,
    }
