"""Camera discovery, frame acquisition, and cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2

from core.config import FRAME_HEIGHT, FRAME_WIDTH, MAX_CAMERA_INDEX


@dataclass(frozen=True)
class CameraInfo:
    """Display-friendly camera description."""

    index: int
    name: str


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or read."""


class CameraManager:
    """Small wrapper around OpenCV camera capture."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.capture: Optional[cv2.VideoCapture] = None

    @staticmethod
    def discover_cameras(max_index: int = MAX_CAMERA_INDEX) -> list[CameraInfo]:
        """Probe common local webcam indexes.

        OpenCV does not expose a cross-platform camera list, so probing is the
        most reliable dependency-free approach for built-in and USB webcams.
        """

        cameras: list[CameraInfo] = []
        for index in range(max_index):
            # OpenCV does not provide a universal camera listing API, so each
            # likely device index is opened just long enough to verify a frame.
            capture = cv2.VideoCapture(index)
            if capture is not None and capture.isOpened():
                ok, _ = capture.read()
                if ok:
                    cameras.append(CameraInfo(index=index, name=f"Camera {index}"))
            if capture is not None:
                capture.release()
        return cameras

    def open(self) -> None:
        """Open the selected camera and configure resolution."""

        self.release()
        self.capture = cv2.VideoCapture(self.camera_index)
        if not self.capture.isOpened():
            self.release()
            raise CameraError(
                "Camera could not be opened. Check permissions, connection, and selection."
            )

        # Request a consistent capture size; actual output can still vary by device.
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        """Read one frame from the active camera."""

        if self.capture is None or not self.capture.isOpened():
            raise CameraError("Camera is not running.")

        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise CameraError("Camera stream was interrupted or returned an empty frame.")

        return frame

    def release(self) -> None:
        """Release camera resources."""

        if self.capture is not None:
            self.capture.release()
        self.capture = None

    def switch(self, camera_index: int) -> None:
        """Switch to a different camera index."""

        if camera_index == self.camera_index and self.capture is not None:
            return

        self.camera_index = camera_index
        self.open()
