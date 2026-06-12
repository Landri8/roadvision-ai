# RoadVision AI

RoadVision AI is a Streamlit application for real-time road object detection. It captures a webcam feed with OpenCV, runs YOLOv8 inference, and renders bounding boxes, labels, confidence scores, FPS, model name, and camera status directly over the video.

## Features

- Live webcam detection from built-in or external cameras
- YOLOv8 object detection with a road-focused COCO class filter
- Detection support for people, bicycles, cars, motorcycles, buses, trucks, traffic lights, stop signs, parking meters, fire hydrants, and trains
- Full-screen camera-first interface with floating controls
- Cached model loading for faster Streamlit reruns
- Clear handling for missing cameras, invalid frames, interrupted streams, and model loading failures
- Streamlit Cloud deployment files for Python and Linux system dependencies

## Project Structure

```text
roadvision-ai/
  app.py                  # Streamlit entrypoint and detection loop
  core/
    camera.py             # OpenCV camera discovery and frame capture
    config.py             # Runtime defaults and road class filter
    detector.py           # YOLOv8 model loading and prediction
    renderer.py           # Bounding boxes, labels, and frame overlays
  ui/
    controls.py           # Floating Streamlit controls and page styling
    overlays.py           # Optional text status helpers
  assets/
    .gitkeep
  packages.txt            # Debian packages for Streamlit Cloud
  requirements.txt        # Python dependencies
  README.md
```

## Requirements

- Python 3.11 or 3.12
- A local webcam for live camera mode
- pip

The app uses `opencv-python-headless` for cloud-friendly OpenCV imports. Streamlit Cloud installs the Linux packages listed in `packages.txt`.

## Local Setup

From the repository root:

```bash
cd roadvision-ai
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, then choose **Start Camera**.

## Configuration

Main runtime settings are in `core/config.py`:

- `MODEL_NAME`: YOLO model file or model name. Default: `yolov8n.pt`
- `CONFIDENCE_THRESHOLD`: minimum detection confidence. Default: `0.40`
- `IOU_THRESHOLD`: non-max suppression overlap threshold. Default: `0.50`
- `FRAME_WIDTH` and `FRAME_HEIGHT`: requested camera resolution
- `TARGET_FPS`: frame loop target
- `ROAD_RELEVANT_CLASSES`: COCO classes displayed by the app

`yolov8n.pt` is included for lightweight real-time inference. You can switch to a larger YOLOv8 model if the deployment machine has enough CPU or GPU capacity.

## Streamlit Cloud Deployment

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create a new app from the repository.
3. Set the app entrypoint to:

```text
app.py
```

This repository already has `requirements.txt` and `packages.txt` beside `app.py`, which is the intended deployment layout. If you later move the app into a parent repository, set the entrypoint to:

```text
roadvision-ai/app.py
```

In that nested layout, keep `requirements.txt` beside the entrypoint and place `packages.txt` at the repository root so Streamlit Cloud can install the apt packages.

4. In advanced settings, select Python 3.11 or 3.12.
5. Deploy.

Deployment files included in this repo:

- `requirements.txt`: installs Streamlit, Ultralytics, OpenCV headless, NumPy, and Pillow
- `packages.txt`: installs Linux shared libraries needed by OpenCV on Streamlit Cloud

## Important Deployment Note

This app uses `cv2.VideoCapture`, so it reads cameras attached to the machine running Streamlit. On Streamlit Cloud, that machine is a remote Linux server, not the visitor's laptop. The app is deployment-ready for server-side execution, but browser webcam capture requires a WebRTC-based implementation such as `streamlit-webrtc`.

## Troubleshooting

### `ImportError: libGL.so.1`

Make sure `packages.txt` exists beside `app.py` and contains:

```text
libgl1
libglib2.0-0
```

Also make sure `requirements.txt` uses `opencv-python-headless`, not `opencv-python`.

### No Camera Detected

- Confirm the webcam is connected to the machine running Streamlit.
- On macOS, grant camera permission to the terminal or Python runtime.
- On remote deployments, remember that local browser webcams are not available through `cv2.VideoCapture`.

### Model Download or Cache Errors

The app redirects Ultralytics, matplotlib, and cache directories to temporary storage so cloud deployments do not need write access to the repository. If the model cannot load, confirm the app has network access on first run or keep `yolov8n.pt` committed with the project.
