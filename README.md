# Custom-ADAS
<img width="1608" height="607" alt="365633291-2b760ed9-83fc-468c-ac93-771f388f4ac5" src="https://github.com/user-attachments/assets/f4293916-add3-4564-b6d2-d60b8a40befb" />
<img width="1594" height="635" alt="365633339-5e919a54-eab4-4453-9238-c72d34fd2b68" src="https://github.com/user-attachments/assets/87cd0aa9-b7f1-4a03-9500-ba04859c2dbd" />

A lightweight **Advanced Driver-Assistance System (ADAS)** for the **NVIDIA Jetson Nano**.

It runs real-time object detection on the Jetson GPU using the built-in
[`jetson-inference`](https://github.com/dusty-nv/jetson-inference) `detectNet`
engine, then layers driver-assistance features on top:

- 🚗 **Vehicle / hazard detection** — `detectNet` (SSD-Mobilenet-v2 by default)
- 📏 **Distance estimation** — pinhole-camera model from bounding-box width
- 🚦 **Multi-level proximity alerts** — `CRITICAL` / `WARNING` / `CAUTION` / `SAFE`
- 🛣️ **Lane detection** — HSV mask + Canny + Hough lines
- 📡 **Radar overlay** — heads-up proximity blips with range rings
- 🌐 **Web streaming** — view the annotated feed from any browser (MJPEG)

---

## Architecture

```
                       ┌──────────────────────┐
  CSI / USB / RTSP ───▶│  JetsonDetector       │  jetson-inference detectNet
                       │  (detector.py)        │  → detections + BGR frame
                       └──────────┬───────────┘
                                  ▼
                       ┌──────────────────────┐
                       │  ADASPipeline         │
                       │  (pipeline.py)        │
                       │   ├─ DistanceEstimator│  distance + alert level
                       │   ├─ LaneDetector     │  lane lines
                       │   └─ RadarOverlay     │  proximity HUD
                       └──────────┬───────────┘
                                  ▼ annotated frames
                       ┌──────────────────────┐
                       │  Flask MJPEG server   │  http://<jetson-ip>:8000/
                       │  (web.py)             │
                       └──────────────────────┘
```

Only `detector.py` touches the Jetson libraries; every other module is plain
OpenCV / NumPy, which keeps the system easy to read, test and extend.

---

## Project layout

```
Custom-ADAS/
├── run.py                 # entry point / CLI
├── adas/
│   ├── config.py          # all tunable parameters (Config dataclass)
│   ├── detector.py        # Jetson detectNet wrapper + frame capture
│   ├── distance.py        # distance estimation + alert classification
│   ├── lane.py            # lane-line detection
│   ├── radar.py           # heads-up radar overlay
│   ├── pipeline.py        # combines everything into annotated frames
│   └── web.py             # Flask MJPEG streaming server
├── templates/
│   └── index.html         # web dashboard
├── scripts/
│   └── calibrate_focal_length.py
├── requirements.txt
└── README.md
```

---

## Requirements

- **NVIDIA Jetson Nano** (or other Jetson) running JetPack / L4T
- [`jetson-inference`](https://github.com/dusty-nv/jetson-inference) built and installed
- OpenCV (`cv2`) — ships with JetPack
- Python 3.6+
- A camera: CSI (e.g. IMX219/Raspberry Pi Cam), USB/V4L2, or an RTSP stream

> `jetson-inference` and OpenCV are **not** installed via `pip` — they come
> from the Jetson platform. `requirements.txt` only covers the pip packages
> (Flask, NumPy).

---

## Installation

```bash
# 1. Build jetson-inference (first time only) — follow the official guide:
#    https://github.com/dusty-nv/jetson-inference/blob/master/docs/building-repo-2.md
#    The installer downloads the detectNet models (e.g. ssd-mobilenet-v2).

# 2. Clone this repo on the Jetson
git clone https://github.com/RobertSloan22/Custom-ADAS.git
cd Custom-ADAS

# 3. Install the Python deps
pip3 install -r requirements.txt
```

---

## Usage

```bash
# Stream to the browser (default) using a CSI camera
python3 run.py

# Then open  http://<jetson-ip>:8000/  on any device on the network
```

Common options:

```bash
# USB camera + custom port
python3 run.py --camera /dev/video0 --port 5000

# Upside-down CSI camera (rotate 180°)
python3 run.py --flip 2

# Local OpenCV window instead of web streaming (needs a display)
python3 run.py --display local

# Toggle features off
python3 run.py --no-lane --no-radar

# Different detection model / threshold
python3 run.py --model ssd-inception-v2 --threshold 0.4
```

Run `python3 run.py --help` for the full list.

---

## Camera calibration (important for accurate distance)

Distance is derived from the pinhole model:

```
distance = (real_width × focal_length) / pixel_width
```

The default `focal_length_px = 700` is a starting point. Calibrate it once for
your camera:

1. Put an object of known width at a known distance.
2. Note its bounding-box width in pixels.
3. Compute the focal length:

```bash
python3 scripts/calibrate_focal_length.py --real-width 6 --distance 30 --pixel-width 140
# focal_length_px = 700.0
```

Then pass `--focal-length <value>` to `run.py` (or edit `Config.focal_length_px`).

---

## Configuration

Every tunable lives in [`adas/config.py`](adas/config.py) as a `Config`
dataclass — camera source, model, confidence threshold, hazard classes,
per-class real-world widths, alert distance thresholds, lane HSV range, Canny
and Hough parameters, and web-server settings. Override fields via CLI flags or
construct a `Config` directly when embedding the pipeline in your own code:

```python
from adas import ADASPipeline, Config

pipeline = ADASPipeline(Config(camera="/dev/video0", critical_distance_ft=15))
for frame in pipeline.frames():
    ...  # frame is an annotated BGR numpy array
```

---

## Alert levels

| Level      | Distance   | Colour    |
|------------|------------|-----------|
| `CRITICAL` | < 10 ft    | 🔴 Red    |
| `WARNING`  | < 30 ft    | 🟠 Orange |
| `CAUTION`  | < 50 ft    | 🟡 Yellow |
| `SAFE`     | ≥ 50 ft    | 🟢 Green  |

Thresholds are configurable in `Config`.

---

## License

[MIT](LICENSE) © 2026 Robert Sloan
