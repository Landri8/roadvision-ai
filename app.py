"""RoadVision AI - browser-based real-time road object detection."""

from __future__ import annotations

import os
import tempfile
import time

# Streamlit Cloud uses a read-only source checkout for some library caches.
# Point generated model/config files to /tmp so Ultralytics and matplotlib can
# initialize without trying to write inside the repository.
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "Ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "roadvision-cache"))
for cache_path in (
    os.environ["YOLO_CONFIG_DIR"],
    os.environ["MPLCONFIGDIR"],
    os.environ["XDG_CACHE_HOME"],
):
    os.makedirs(cache_path, exist_ok=True)

import cv2
import numpy as np
import streamlit as st

from core.camera import CameraError, CameraManager
from core.config import AppConfig
from core.detector import DetectorError, RoadObjectDetector
from core.renderer import draw_detections, draw_status_overlay, to_rgb
from ui.controls import (
    inject_control_styles,
    initialize_control_state,
    render_brand_badge,
    render_controls,
)


st.set_page_config(
    page_title="RoadVision AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_detector(config: AppConfig) -> RoadObjectDetector:
    """Load YOLO once and reuse the same instance across Streamlit reruns."""

    return RoadObjectDetector(config)


@st.cache_data(ttl=10, show_spinner=False)
def discover_cameras() -> list:
    """Cache camera probing briefly to avoid reopening devices on every rerun."""

    return CameraManager.discover_cameras()


def get_camera_manager(camera_index: int, config: AppConfig) -> CameraManager:
    """Create or reuse the OpenCV camera manager stored in Streamlit session state."""

    manager = st.session_state.get("camera_manager")
    if manager is None:
        manager = CameraManager(
            camera_index=camera_index,
            width=config.frame_width,
            height=config.frame_height,
        )
        st.session_state.camera_manager = manager
    return manager


def draw_centered_text(
    frame: np.ndarray,
    text: str,
    y: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
) -> None:
    """Draw horizontally centered OpenCV text using measured bounds."""

    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, (frame.shape[1] - text_size[0]) // 2)
    cv2.putText(
        frame,
        text,
        (x, y + text_size[1] // 2 - baseline),
        font,
        scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def blank_frame(config: AppConfig, status: str) -> np.ndarray:
    """Create a polished placeholder frame before the camera starts."""

    frame = np.zeros((config.frame_height, config.frame_width, 3), dtype=np.uint8)
    frame[:] = (7, 9, 13)

    center_y = config.frame_height // 2
    draw_centered_text(
        frame=frame,
        text="RoadVision AI",
        y=center_y - 24,
        scale=1.16,
        color=(245, 247, 250),
        thickness=2,
    )
    draw_centered_text(
        frame=frame,
        text="Start camera to begin detection",
        y=center_y + 28,
        scale=0.62,
        color=(158, 171, 190),
        thickness=1,
        font=cv2.FONT_HERSHEY_SIMPLEX,
    )
    fps = float(st.session_state.get("last_fps", 0.0))
    return draw_status_overlay(frame, fps, config.model_name, status)


def stop_camera() -> None:
    """Release the active camera without clearing the rest of the UI state."""

    manager = st.session_state.get("camera_manager")
    if manager is not None:
        manager.release()


def run_detection_loop(
    frame_slot,
    detector: RoadObjectDetector,
    config: AppConfig,
    camera_index: int,
    confidence_threshold: float,
) -> None:
    """Capture, infer, render, and update the browser frame."""

    manager = get_camera_manager(camera_index, config)

    try:
        if manager.capture is None or manager.camera_index != camera_index:
            manager.switch(camera_index)
    except CameraError as exc:
        st.session_state.camera_running = False
        st.session_state.camera_error = str(exc)
        stop_camera()
        frame_slot.image(to_rgb(blank_frame(config, "Camera Error")), use_container_width=True)
        st.rerun()
        return

    frame_interval = 1.0 / max(1, config.target_fps)
    last_frame_time = time.perf_counter()

    while st.session_state.camera_running:
        loop_start = time.perf_counter()
        try:
            frame = manager.read()
            detections = detector.predict(frame, confidence_threshold)
            rendered = draw_detections(frame, detections)

            now = time.perf_counter()
            fps = 1.0 / max(now - last_frame_time, 1e-6)
            last_frame_time = now
            st.session_state.last_fps = fps

            rendered = draw_status_overlay(rendered, fps, config.model_name, "Running")
            frame_slot.image(to_rgb(rendered), use_container_width=True)
        except (CameraError, DetectorError) as exc:
            st.session_state.camera_running = False
            st.session_state.camera_error = str(exc)
            frame_slot.image(to_rgb(blank_frame(config, "Error")), use_container_width=True)
            stop_camera()
            st.rerun()
            break

        elapsed = time.perf_counter() - loop_start
        if elapsed < frame_interval:
            # Keep the app responsive while avoiding unnecessary CPU churn.
            time.sleep(frame_interval - elapsed)


def main() -> None:
    """Render controls, load the detector, and run the Streamlit application."""

    config = AppConfig()
    initialize_control_state()
    inject_control_styles()

    try:
        detector = load_detector(config)
    except DetectorError as exc:
        st.error(str(exc))
        return

    cameras = discover_cameras()
    selections = render_controls(cameras)
    render_brand_badge()

    frame_slot = st.empty()

    if st.session_state.camera_error:
        st.error(st.session_state.camera_error)

    if not st.session_state.camera_running:
        stop_camera()
        status = "Ready" if cameras else "No Camera"
        frame_slot.image(to_rgb(blank_frame(config, status)), use_container_width=True)
        if not cameras and not st.session_state.camera_error:
            st.warning(
                "No webcam was detected. Connect a camera, grant camera permissions, "
                "then refresh the app."
            )
        return

    run_detection_loop(
        frame_slot=frame_slot,
        detector=detector,
        config=config,
        camera_index=int(selections["camera_index"]),
        confidence_threshold=float(selections["confidence_threshold"]),
    )


if __name__ == "__main__":
    main()
