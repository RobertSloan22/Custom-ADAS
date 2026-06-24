"""Custom-ADAS: a lightweight Advanced Driver-Assistance System for the
NVIDIA Jetson Nano.

Combines Jetson ``detectNet`` object detection with distance estimation,
multi-level proximity alerts, lane detection and a heads-up radar overlay,
streamed to the browser over MJPEG.
"""

from .config import Config
from .distance import AlertLevel, DistanceEstimator, Hazard
from .pipeline import ADASPipeline

__version__ = "1.0.0"

__all__ = [
    "Config",
    "ADASPipeline",
    "DistanceEstimator",
    "Hazard",
    "AlertLevel",
]
