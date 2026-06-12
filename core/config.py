"""Central configuration for RoadVision AI."""

from __future__ import annotations

from dataclasses import dataclass


MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.40
IOU_THRESHOLD = 0.50

# Capture and inference defaults favor smooth real-time webcam performance.
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

MAX_CAMERA_INDEX = 6
INFERENCE_IMAGE_SIZE = 640


ROAD_RELEVANT_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
    "parking meter",
    "fire hydrant",
    "train",
}


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings shared across the app."""

    model_name: str = MODEL_NAME
    confidence_threshold: float = CONFIDENCE_THRESHOLD
    iou_threshold: float = IOU_THRESHOLD
    frame_width: int = FRAME_WIDTH
    frame_height: int = FRAME_HEIGHT
    target_fps: int = TARGET_FPS
    inference_image_size: int = INFERENCE_IMAGE_SIZE
