"""Hand landmark detection using MediaPipe Hands."""

import cv2
import mediapipe as mp


class HandTracker:
    """Reusable MediaPipe hand tracker for camera frames."""

    def __init__(
        self,
        max_num_hands: int = 1,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.7,
    ) -> None:
        self._hands_module = mp.solutions.hands
        self._hands = self._hands_module.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def detect_landmarks(self, frame) -> dict:
        """
        Detect hand landmarks from an OpenCV frame.

        Args:
            frame: BGR image frame from OpenCV.

        Returns:
            Dictionary of landmark names/ids mapped to normalized x, y, z values.
        """
        if frame is None:
            raise ValueError("Frame cannot be None.")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            return {}

        first_hand = results.multi_hand_landmarks[0]
        landmarks = {}

        for index, landmark in enumerate(first_hand.landmark):
            landmarks[str(index)] = {
                "x": landmark.x,
                "y": landmark.y,
                "z": landmark.z,
            }

        return landmarks

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()
