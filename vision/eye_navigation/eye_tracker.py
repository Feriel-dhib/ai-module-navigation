"""Eye tracking helpers using MediaPipe Face Mesh."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger(__name__)

# Face mesh landmarks for eye contour and iris.
LEFT_EYE_CONTOUR = (33, 133, 159, 145)
RIGHT_EYE_CONTOUR = (362, 263, 386, 374)
LEFT_IRIS = (468, 469, 470, 471)
RIGHT_IRIS = (473, 474, 475, 476)
_MIN_LANDMARKS_FOR_IRIS = 478


@dataclass
class EyeTrackingResult:
    """Output of one face frame analysis."""

    face_found: bool
    left_ratio: Optional[Tuple[float, float]]
    right_ratio: Optional[Tuple[float, float]]
    left_ear: Optional[float]
    right_ear: Optional[float]


class EyeTracker:
    """Extract gaze and eye openness features from a BGR frame."""

    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._has_iris = True
        try:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=max_num_faces,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        except Exception:
            logger.warning(
                "FaceMesh with refine_landmarks=True failed; "
                "falling back without iris refinement."
            )
            self._has_iris = False
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=max_num_faces,
                refine_landmarks=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._face_mesh.close()

    def analyze_frame(self, frame: np.ndarray) -> EyeTrackingResult:
        """Analyze a single BGR frame and return eye navigation features."""
        if frame is None or frame.size == 0:
            raise ValueError("Frame cannot be empty.")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return EyeTrackingResult(
                face_found=False,
                left_ratio=None,
                right_ratio=None,
                left_ear=None,
                right_ear=None,
            )

        landmarks = results.multi_face_landmarks[0].landmark
        frame_h, frame_w = frame.shape[:2]

        has_iris = self._has_iris and len(landmarks) >= _MIN_LANDMARKS_FOR_IRIS

        left_ratio: Optional[Tuple[float, float]] = None
        right_ratio: Optional[Tuple[float, float]] = None
        if has_iris:
            try:
                left_ratio = self._compute_iris_ratio(
                    landmarks, LEFT_EYE_CONTOUR, LEFT_IRIS, frame_w, frame_h,
                )
                right_ratio = self._compute_iris_ratio(
                    landmarks, RIGHT_EYE_CONTOUR, RIGHT_IRIS, frame_w, frame_h,
                )
            except (IndexError, Exception) as exc:
                logger.debug("Iris ratio computation failed: %s", exc)
                left_ratio = None
                right_ratio = None

        if left_ratio is None and right_ratio is None:
            left_ratio = self._estimate_ratio_from_contour(
                landmarks, LEFT_EYE_CONTOUR, frame_w, frame_h,
            )
            right_ratio = self._estimate_ratio_from_contour(
                landmarks, RIGHT_EYE_CONTOUR, frame_w, frame_h,
            )

        left_ear = self._eye_aspect_ratio(landmarks, LEFT_EYE_CONTOUR, frame_w, frame_h)
        right_ear = self._eye_aspect_ratio(landmarks, RIGHT_EYE_CONTOUR, frame_w, frame_h)

        return EyeTrackingResult(
            face_found=True,
            left_ratio=left_ratio,
            right_ratio=right_ratio,
            left_ear=left_ear,
            right_ear=right_ear,
        )

    @staticmethod
    def _lm_xy(landmarks, idx: int, w: int, h: int) -> Tuple[float, float]:
        lm = landmarks[idx]
        return float(lm.x * w), float(lm.y * h)

    @classmethod
    def _estimate_ratio_from_contour(
        cls,
        landmarks,
        eye_indices: Tuple[int, int, int, int],
        w: int,
        h: int,
    ) -> Optional[Tuple[float, float]]:
        """Approximate gaze from eye contour alone (no iris landmarks)."""
        left_idx, right_idx, up_idx, down_idx = eye_indices
        try:
            eye_left = cls._lm_xy(landmarks, left_idx, w, h)
            eye_right = cls._lm_xy(landmarks, right_idx, w, h)
            eye_up = cls._lm_xy(landmarks, up_idx, w, h)
            eye_down = cls._lm_xy(landmarks, down_idx, w, h)
        except (IndexError, Exception):
            return None

        cx = (eye_left[0] + eye_right[0]) / 2.0
        cy = (eye_up[1] + eye_down[1]) / 2.0
        eye_width = max(abs(eye_right[0] - eye_left[0]), 1e-6)
        eye_height = max(abs(eye_down[1] - eye_up[1]), 1e-6)
        return (
            float(np.clip((cx - eye_left[0]) / eye_width, 0.0, 1.0)),
            float(np.clip((cy - eye_up[1]) / eye_height, 0.0, 1.0)),
        )

    @classmethod
    def _compute_iris_ratio(
        cls,
        landmarks,
        eye_indices: Tuple[int, int, int, int],
        iris_indices: Tuple[int, int, int, int],
        w: int,
        h: int,
    ) -> Optional[Tuple[float, float]]:
        """Return normalized iris position inside eye box as (x_ratio, y_ratio)."""
        left_idx, right_idx, up_idx, down_idx = eye_indices

        eye_left = cls._lm_xy(landmarks, left_idx, w, h)
        eye_right = cls._lm_xy(landmarks, right_idx, w, h)
        eye_up = cls._lm_xy(landmarks, up_idx, w, h)
        eye_down = cls._lm_xy(landmarks, down_idx, w, h)

        eye_width = max(abs(eye_right[0] - eye_left[0]), 1e-6)
        eye_height = max(abs(eye_down[1] - eye_up[1]), 1e-6)

        iris_points = [cls._lm_xy(landmarks, idx, w, h) for idx in iris_indices]
        iris_center_x = float(sum(p[0] for p in iris_points) / len(iris_points))
        iris_center_y = float(sum(p[1] for p in iris_points) / len(iris_points))

        x_ratio = (iris_center_x - eye_left[0]) / eye_width
        y_ratio = (iris_center_y - eye_up[1]) / eye_height

        return (float(np.clip(x_ratio, 0.0, 1.0)), float(np.clip(y_ratio, 0.0, 1.0)))

    @classmethod
    def _eye_aspect_ratio(
        cls,
        landmarks,
        eye_indices: Tuple[int, int, int, int],
        w: int,
        h: int,
    ) -> float:
        """Compute a simple EAR from 4 points: left, right, upper, lower."""
        left_idx, right_idx, up_idx, down_idx = eye_indices
        eye_left = cls._lm_xy(landmarks, left_idx, w, h)
        eye_right = cls._lm_xy(landmarks, right_idx, w, h)
        eye_up = cls._lm_xy(landmarks, up_idx, w, h)
        eye_down = cls._lm_xy(landmarks, down_idx, w, h)

        horizontal = np.linalg.norm(np.array(eye_right) - np.array(eye_left))
        vertical = np.linalg.norm(np.array(eye_down) - np.array(eye_up))
        return float(vertical / max(horizontal, 1e-6))
