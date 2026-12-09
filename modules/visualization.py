"""Skeleton rendering and downloadable PNG encoding."""

import cv2
import numpy as np

from modules.pose_estimation import PoseObservation, usable
from utils import config as cfg


POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18),
    (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32),
    (27, 31), (28, 32),
)


def draw_skeleton(
    original_rgb: np.ndarray,
    observation: PoseObservation,
) -> np.ndarray:
    annotated = original_rgb.copy()
    height, width = annotated.shape[:2]
    stroke_scale = min(4, max(1, round(max(width, height) / 640)))
    line_thickness = max(1, cfg.SKELETON_THICKNESS * stroke_scale)
    landmark_radius = max(2, cfg.LANDMARK_RADIUS * stroke_scale)
    points = {
        point.index: point
        for point in observation.landmarks
        if usable(point)
    }

    def pixel(index: int) -> tuple[int, int]:
        point = points[index]
        return (
            round(point.x * (width - 1)),
            round(point.y * (height - 1)),
        )

    for start, end in POSE_CONNECTIONS:
        if start in points and end in points:
            cv2.line(
                annotated, pixel(start), pixel(end),
                cfg.SKELETON_COLOR,
                line_thickness,
                cv2.LINE_AA,
            )

    for index in points:
        cv2.circle(
            annotated, pixel(index), landmark_radius,
            cfg.LANDMARK_COLOR, -1, cv2.LINE_AA,
        )

    return annotated


def encode_png(image_rgb: np.ndarray) -> bytes:
    success, buffer = cv2.imencode(
        ".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    )
    if not success:
        raise ValueError("Could not encode the annotated image.")
    return buffer.tobytes()
