"""Central configuration for the Custom-ADAS system.

All tunable parameters live here so the rest of the package stays free of
magic numbers. Override any field at construction time, e.g.::

    cfg = Config(camera="/dev/video0", web_port=5000)
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Config:
    # --- Camera / video source -------------------------------------------
    # Jetson video source URI. Examples:
    #   "csi://0"               -> CSI ribbon camera (e.g. IMX219)
    #   "/dev/video0"           -> USB / V4L2 camera
    #   "rtsp://user:pw@host"   -> network stream
    #   "/path/to/clip.mp4"     -> video file
    camera: str = "csi://0"
    capture_width: int = 1280
    capture_height: int = 720
    flip_method: int = 0  # CSI cameras are often mounted upside down -> try 2

    # --- detectNet model --------------------------------------------------
    # Built-in pre-trained networks shipped with jetson-inference. Common:
    #   "ssd-mobilenet-v2" (default, fast, COCO-91 classes)
    #   "ssd-inception-v2"
    model: str = "ssd-mobilenet-v2"
    confidence_threshold: float = 0.5

    # Object classes (as reported by detectNet.GetClassDesc) that we treat as
    # collision hazards and run distance estimation against.
    hazard_classes: Tuple[str, ...] = (
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "person",
    )

    # --- Distance estimation ---------------------------------------------
    # Pinhole model: distance = (real_width * focal_length) / pixel_width
    # Calibrate focal_length_px for your specific camera (see README).
    focal_length_px: float = 700.0
    # Average real-world width (in feet) of a hazard, keyed by class. Anything
    # not listed falls back to ``default_real_width_ft``.
    real_width_ft: dict = field(
        default_factory=lambda: {
            "car": 6.0,
            "truck": 8.0,
            "bus": 8.5,
            "motorcycle": 2.5,
            "bicycle": 2.0,
            "person": 1.5,
        }
    )
    default_real_width_ft: float = 6.0

    # --- Proximity alert thresholds (feet) -------------------------------
    critical_distance_ft: float = 10.0
    warning_distance_ft: float = 30.0
    caution_distance_ft: float = 50.0

    # --- Feature toggles --------------------------------------------------
    enable_lane_detection: bool = True
    enable_radar_overlay: bool = True
    enable_distance_alerts: bool = True
    show_fps: bool = True

    # --- Lane detection (HSV mask + Canny + Hough) -----------------------
    lane_hsv_lower: Tuple[int, int, int] = (18, 94, 140)
    lane_hsv_upper: Tuple[int, int, int] = (48, 255, 255)
    canny_low: int = 74
    canny_high: int = 150
    hough_threshold: int = 50
    hough_max_line_gap: int = 50

    # --- Web server -------------------------------------------------------
    web_host: str = "0.0.0.0"
    web_port: int = 8000
    jpeg_quality: int = 80

    def real_width_for(self, class_name: str) -> float:
        """Return the assumed real-world width (ft) for a detected class."""
        return self.real_width_ft.get(class_name, self.default_real_width_ft)
