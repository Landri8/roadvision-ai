# RoadVision AI

RoadVision AI is a full-screen Streamlit application for real-time road object detection with YOLOv8, OpenCV, and Python. It opens a live local webcam feed, runs continuous inference, and draws bounding boxes, class labels, confidence scores, FPS, model name, and camera status directly on top of the video.

## Features

- Live webcam detection from built-in or external cameras
- YOLOv8 object recognition with a road-focused COCO class filter
- Detects road and traffic objects such as person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign, parking meter, fire hydrant, and train
- Ignores non-road objects such as cups, bottles, phones, remotes, and other unrelated COCO classes
- Full-screen camera-first browser experience
- Minimal floating camera controls
- Collapsible controls with one top-right hide/show toggle
- Compact FPS, model, and status overlay
- Graceful handling for missing cameras, disconnected cameras, invalid frames, stream interruptions, and model loading failures

## Project Structure

```text
roadvision-ai/
  app.py
  core/
    detector.py
    camera.py
    renderer.py
    config.py
  ui/
    controls.py
    overlays.py
  assets/
  requirements.txt
  README.md
```

## Installation

From this folder:

```bash
cd roadvision-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads `yolov8n.pt` through Ultralytics if it is not already available locally.

## Run

```bash
streamlit run app.py
```

Then open the URL shown by Streamlit. Use **Start Camera** to begin detection, choose a camera from the dropdown, and hide or show the floating controls as needed.

## Notes

- This implementation uses OpenCV camera access on the machine running Streamlit. If you deploy it to a remote server, it will access the server camera, not the viewer's browser camera.
- On macOS, the terminal or Python runtime may need camera permission in System Settings.
- `yolov8n.pt` is selected by default for smooth real-time performance. You can change `MODEL_NAME` in `core/config.py` to use a larger YOLOv8 model if your machine has enough compute.
