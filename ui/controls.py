"""Floating control panel for the Streamlit app."""

from __future__ import annotations

import streamlit as st

from core.camera import CameraInfo
from core.config import CONFIDENCE_THRESHOLD


def inject_control_styles() -> None:
    """Apply full-screen dark UI styling and glass control treatment."""

    st.markdown(
        """
        <style>
            :root {
                color-scheme: dark;
            }

            html, body, [data-testid="stAppViewContainer"], .stApp {
                background: #05070b;
            }

            [data-testid="stHeader"], [data-testid="stToolbar"],
            [data-testid="stDecoration"], footer {
                display: none !important;
            }

            .block-container {
                max-width: 100vw !important;
                padding: 0 !important;
            }

            [data-testid="stVerticalBlock"] {
                gap: 0.25rem;
            }

            div[data-testid="stImage"] {
                height: 100vh;
                width: 100vw;
                overflow: hidden;
                background:
                    radial-gradient(circle at center, rgba(29, 78, 216, 0.12), transparent 38%),
                    #05070b;
            }

            div[data-testid="stImage"] img {
                width: 100vw;
                height: 100vh;
                object-fit: cover;
                display: block;
            }

            .roadvision-title {
                position: fixed;
                left: 24px;
                bottom: 20px;
                z-index: 30;
                padding: 10px 14px;
                border-radius: 16px;
                background: rgba(5, 7, 11, 0.54);
                color: rgba(255, 255, 255, 0.92);
                border: 1px solid rgba(255, 255, 255, 0.14);
                box-shadow: 0 18px 50px rgba(0, 0, 0, 0.25);
                backdrop-filter: blur(18px);
                font: 700 15px/1.1 Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                letter-spacing: 0;
            }

            .roadvision-subtitle {
                display: block;
                margin-top: 3px;
                color: rgba(224, 242, 254, 0.72);
                font-weight: 500;
                font-size: 11px;
            }

            .st-key-roadvision_control_panel {
                position: fixed;
                top: 16px;
                left: 50%;
                transform: translateX(-50%);
                z-index: 40;
                width: min(82vw, 520px);
                padding: 0;
                border-radius: 0;
                background: transparent;
                border: 0;
                box-shadow: none;
                backdrop-filter: none;
                color: white;
            }

            .st-key-roadvision_control_panel [data-testid="stHorizontalBlock"] {
                gap: 0.65rem;
            }

            .st-key-roadvision_control_panel div[data-testid="stSelectbox"],
            .st-key-roadvision_control_panel div[data-testid="stSelectbox"] > div,
            .st-key-roadvision_control_panel div[data-baseweb="select"],
            .st-key-roadvision_control_panel div[data-baseweb="select"] > div {
                border-radius: 999px !important;
                overflow: hidden !important;
            }

            .st-key-controls_visibility_toggle {
                position: fixed;
                top: 16px;
                right: 18px;
                z-index: 52;
                width: 144px;
            }

            div[data-testid="stButton"] button {
                border-radius: 999px;
                border: 1px solid rgba(255, 255, 255, 0.16);
                background: rgba(15, 23, 42, 0.50);
                color: #f8fafc;
                min-height: 40px;
                font-weight: 750;
                box-shadow: 0 14px 38px rgba(0, 0, 0, 0.22);
                backdrop-filter: blur(18px) saturate(130%);
            }

            div[data-testid="stButton"] button:hover {
                border-color: rgba(125, 211, 252, 0.78);
                background: rgba(14, 165, 233, 0.22);
                color: white;
            }

            div[data-testid="stSelectbox"] label {
                color: rgba(226, 232, 240, 0.86);
                font-size: 0;
                height: 0;
                min-height: 0;
                margin: 0;
                padding: 0;
            }

            .stAlert {
                position: fixed;
                bottom: 76px;
                left: 24px;
                z-index: 45;
                width: min(520px, calc(100vw - 48px));
            }

            @media (max-width: 760px) {
                .st-key-roadvision_control_panel {
                    top: 14px;
                    left: 12px;
                    right: 168px;
                    transform: none;
                    width: auto;
                }

                .roadvision-title {
                    left: 12px;
                    bottom: 12px;
                }

                .st-key-controls_visibility_toggle {
                    top: 14px;
                    right: 12px;
                    width: 138px;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_control_state() -> None:
    """Seed Streamlit session state with stable UI and camera defaults."""

    defaults = {
        "camera_running": False,
        "controls_visible": True,
        "camera_index": 0,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "camera_error": "",
        "last_fps": 0.0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def release_active_camera() -> None:
    """Release the current camera capture if it exists."""

    manager = st.session_state.get("camera_manager")
    if manager is not None:
        manager.release()


def render_controls(cameras: list[CameraInfo]) -> dict[str, object]:
    """Render the floating controls and return the selected values."""

    camera_options = [camera.index for camera in cameras] or [0]
    camera_labels = {
        camera.index: f"{camera.name} ({camera.index})" for camera in cameras
    } or {0: "Camera 0"}

    if st.session_state.camera_index not in camera_options:
        st.session_state.camera_index = camera_options[0]

    toggle_label = "Hide Controls" if st.session_state.controls_visible else "Show Controls"

    with st.container(key="controls_visibility_toggle"):
        if st.button(toggle_label, key="toggle_controls_visibility", use_container_width=True):
            st.session_state.controls_visible = not st.session_state.controls_visible
            st.rerun()

    if not st.session_state.controls_visible:
        return {
            "camera_index": st.session_state.camera_index,
            "confidence_threshold": st.session_state.confidence_threshold,
        }

    with st.container(key="roadvision_control_panel"):
        toggle_col, camera_col = st.columns(
            [0.38, 0.62],
            vertical_alignment="bottom",
        )
        with toggle_col:
            camera_toggle_label = "Stop Camera" if st.session_state.camera_running else "Start Camera"
            if st.button(camera_toggle_label, key="camera_toggle", use_container_width=True):
                if st.session_state.camera_running:
                    st.session_state.camera_running = False
                    release_active_camera()
                else:
                    st.session_state.camera_running = True
                st.session_state.camera_error = ""
                st.rerun()
        with camera_col:
            selected_camera = st.selectbox(
                "Camera",
                camera_options,
                format_func=lambda index: camera_labels.get(index, f"Camera {index}"),
                key="camera_index",
                label_visibility="collapsed",
            )

    return {
        "camera_index": int(selected_camera),
        "confidence_threshold": float(st.session_state.confidence_threshold),
    }


def render_brand_badge() -> None:
    """Render the fixed brand label shown over the video feed."""

    st.markdown(
        """
        <div class="roadvision-title">
            RoadVision AI
            <span class="roadvision-subtitle">YOLOv8 live traffic perception</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
