"""Streamlit-facing overlay text and status helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeStatus:
    fps: float
    model_name: str
    camera_status: str
    detections: int = 0


def status_caption(status: RuntimeStatus) -> str:
    """Compact caption used below the stream when needed."""

    return (
        f"FPS {status.fps:.0f} | "
        f"Model {status.model_name.replace('.pt', '')} | "
        f"Status {status.camera_status} | "
        f"Objects {status.detections}"
    )
