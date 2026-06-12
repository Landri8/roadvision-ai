"""YOLOv8 model loading and frame inference."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np

# Keep generated cache/config files outside the repo for cloud deployment.
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "Ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "roadvision-cache"))
for cache_path in (
    os.environ["YOLO_CONFIG_DIR"],
    os.environ["MPLCONFIGDIR"],
    os.environ["XDG_CACHE_HOME"],
):
    os.makedirs(cache_path, exist_ok=True)

from ultralytics import YOLO

from core.config import AppConfig, ROAD_RELEVANT_CLASSES


@dataclass(frozen=True)
class Detection:
    """Single object detection in pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]


class DetectorError(RuntimeError):
    """Raised when the detector cannot load or infer."""


class RoadObjectDetector:
    """Reusable YOLOv8 detector instance."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        try:
            self.model = YOLO(config.model_name)
        except Exception as exc:  # pragma: no cover - depends on model download.
            raise DetectorError(
                f"Unable to load YOLO model '{config.model_name}'. "
                "Confirm ultralytics is installed and the model file can be downloaded."
            ) from exc

        self.names: dict[int, str] = self._normalize_names(self.model.names)

    @staticmethod
    def _normalize_names(names: Any) -> dict[int, str]:
        """Return YOLO class names as a predictable integer-keyed dictionary."""

        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        return {index: str(name) for index, name in enumerate(names)}

    def predict(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
    ) -> list[Detection]:
        """Run object detection on a BGR OpenCV frame."""

        if frame_bgr is None or frame_bgr.size == 0:
            raise DetectorError("Received an invalid or corrupted frame.")

        try:
            results = self.model.predict(
                source=frame_bgr,
                conf=confidence_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.inference_image_size,
                verbose=False,
            )
        except Exception as exc:
            raise DetectorError("YOLO inference failed for the current frame.") from exc

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None:
            return []

        detections: list[Detection] = []
        for box in boxes:
            xyxy_values = box.xyxy[0].detach().cpu().numpy().astype(int)
            class_id = int(box.cls[0].item())
            class_name = self.names.get(class_id, f"class_{class_id}")

            # COCO includes many indoor objects; keep the UI focused on road scenes.
            if class_name.lower() not in ROAD_RELEVANT_CLASSES:
                continue

            confidence = float(box.conf[0].item())
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    xyxy=(
                        int(xyxy_values[0]),
                        int(xyxy_values[1]),
                        int(xyxy_values[2]),
                        int(xyxy_values[3]),
                    ),
                )
            )

        return detections
