"""
visualization.py
Draws bounding boxes, matched names, and similarity scores on frames.
Green = authorized match. Red = unknown / unauthorized.
"""

from typing import List
import cv2
import numpy as np

GREEN = (0, 200, 0)
RED   = (0, 0, 220)
FONT  = cv2.FONT_HERSHEY_SIMPLEX


def draw_face_annotation(
    frame: np.ndarray,
    bbox: List[float],
    matched_name: str,
    similarity_score: float,
    is_authorized: bool,
) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    color = GREEN if (matched_name != "Unknown" and is_authorized) else RED

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"{matched_name} ({similarity_score:.2f})"
    (text_w, text_h), baseline = cv2.getTextSize(label, FONT, 0.55, 1)
    label_y1 = max(0, y1 - text_h - baseline - 4)
    cv2.rectangle(frame, (x1, label_y1), (x1 + text_w + 6, y1), color, -1)
    cv2.putText(
        frame, label,
        (x1 + 3, y1 - 4 if y1 - 4 > 0 else text_h),
        FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )
    return frame


def draw_frame_metadata(frame: np.ndarray, camera_id: str, timestamp: str) -> np.ndarray:
    cv2.putText(
        frame, f"{camera_id} | {timestamp}",
        (10, 25), FONT, 0.6, (255, 255, 0), 1, cv2.LINE_AA,
    )
    return frame
