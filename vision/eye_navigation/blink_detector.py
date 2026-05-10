"""Blink detection using Eye Aspect Ratio (EAR)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BlinkState:
    """Current blink state returned per frame."""

    clicked: bool
    closed_frames: int


class BlinkDetector:
    """Detect short blink as click/select action."""

    def __init__(
        self,
        ear_threshold: float = 0.2,
        min_closed_frames: int = 1,
        max_closed_frames_for_click: int = 6,
    ) -> None:
        self._ear_threshold = ear_threshold
        self._min_closed_frames = min_closed_frames
        self._max_closed_frames_for_click = max_closed_frames_for_click
        self._closed_frames = 0
        self._was_closed = False

    def reset(self) -> None:
        """Reset detector state."""
        self._closed_frames = 0
        self._was_closed = False

    def update(self, left_ear: float | None, right_ear: float | None) -> BlinkState:
        """Update detector with current EAR values."""
        if left_ear is None or right_ear is None:
            self._closed_frames = 0
            self._was_closed = False
            return BlinkState(clicked=False, closed_frames=0)

        avg_ear = (left_ear + right_ear) / 2.0
        is_closed = avg_ear < self._ear_threshold

        clicked = False
        if is_closed:
            self._closed_frames += 1
            self._was_closed = True
        else:
            if self._was_closed:
                if self._min_closed_frames <= self._closed_frames <= self._max_closed_frames_for_click:
                    clicked = True
            self._closed_frames = 0
            self._was_closed = False

        return BlinkState(clicked=clicked, closed_frames=self._closed_frames)
