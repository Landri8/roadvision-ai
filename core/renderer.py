"""Video-frame rendering helpers for detections and overlays."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

from core.detector import Detection


FONT = cv2.FONT_HERSHEY_SIMPLEX


def class_color(class_name: str) -> tuple[int, int, int]:
    """Generate a stable bright BGR color for a class label."""

    # Hashing keeps the same class visually consistent across frames and reruns.
    digest = hashlib.md5(class_name.encode("utf-8")).digest()
    color = tuple(80 + value % 176 for value in digest[:3])
    return int(color[0]), int(color[1]), int(color[2])


def draw_detections(frame_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes, labels, and confidence scores."""

    output = frame_bgr.copy()
    height, width = output.shape[:2]

    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))

        color = class_color(detection.class_name)
        label = f"{detection.class_name.title()} {detection.confidence * 100:.0f}%"

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 3, lineType=cv2.LINE_AA)

        text_size, baseline = cv2.getTextSize(label, FONT, 0.7, 2)
        label_width, label_height = text_size
        label_y1 = max(0, y1 - label_height - baseline - 10)
        label_y2 = label_y1 + label_height + baseline + 10
        label_x2 = min(width - 1, x1 + label_width + 16)

        # Blend the label plate into the frame so text stays readable on traffic footage.
        overlay = output.copy()
        cv2.rectangle(overlay, (x1, label_y1), (label_x2, label_y2), color, -1)
        output = cv2.addWeighted(overlay, 0.82, output, 0.18, 0)

        cv2.putText(
            output,
            label,
            (x1 + 8, label_y2 - baseline - 5),
            FONT,
            0.7,
            (255, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )

    return output


def draw_status_overlay(
    frame_bgr: np.ndarray,
    fps: float,
    model_name: str,
    status: str,
) -> np.ndarray:
    """Draw compact system status in the bottom-right corner."""

    output = frame_bgr.copy()
    lines = [f"FPS: {fps:.0f}", f"Model: {model_name.replace('.pt', '')}", f"Status: {status}"]
    height, width = output.shape[:2]

    panel_w, panel_h = 174, 78
    panel_x = max(16, width - panel_w - 20)
    panel_y = max(16, height - panel_h - 20)
    overlay = output.copy()
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (15, 18, 24),
        -1,
    )
    output = cv2.addWeighted(overlay, 0.65, output, 0.35, 0)
    cv2.rectangle(
        output,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )

    for index, line in enumerate(lines):
        cv2.putText(
            output,
            line,
            (panel_x + 12, panel_y + 23 + index * 20),
            FONT,
            0.48,
            (235, 245, 255),
            1,
            lineType=cv2.LINE_AA,
        )

    return output


def to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame for Streamlit display."""

    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
