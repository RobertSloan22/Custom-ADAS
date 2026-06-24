"""Distance estimation and proximity-alert classification.

Distance is estimated with the pinhole-camera model from the apparent
(pixel) width of a detected object's bounding box. This requires a one-time
focal-length calibration per camera (see README).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

from .config import Config


class AlertLevel(Enum):
    """Proximity severity, ordered from least to most severe."""

    SAFE = "SAFE"
    CAUTION = "CAUTION"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"

    @property
    def color_bgr(self) -> Tuple[int, int, int]:
        return {
            AlertLevel.SAFE: (0, 255, 0),      # green
            AlertLevel.CAUTION: (0, 255, 255),  # yellow
            AlertLevel.WARNING: (0, 165, 255),  # orange
            AlertLevel.CRITICAL: (0, 0, 255),   # red
        }[self]


@dataclass
class Hazard:
    """A detected object with its estimated distance and alert level."""

    class_name: str
    confidence: float
    # Bounding box in pixel coordinates (left, top, right, bottom).
    box: Tuple[int, int, int, int]
    distance_ft: float
    level: AlertLevel

    @property
    def width_px(self) -> int:
        return self.box[2] - self.box[0]


class DistanceEstimator:
    """Estimates distance to hazards and assigns an alert level."""

    def __init__(self, config: Config):
        self.config = config

    def estimate_distance_ft(self, class_name: str, pixel_width: float) -> float:
        """Pinhole model: distance = (real_width * focal_length) / pixel_width."""
        if pixel_width <= 0:
            return float("inf")
        real_width = self.config.real_width_for(class_name)
        return (real_width * self.config.focal_length_px) / pixel_width

    def classify(self, distance_ft: float) -> AlertLevel:
        cfg = self.config
        if distance_ft < cfg.critical_distance_ft:
            return AlertLevel.CRITICAL
        if distance_ft < cfg.warning_distance_ft:
            return AlertLevel.WARNING
        if distance_ft < cfg.caution_distance_ft:
            return AlertLevel.CAUTION
        return AlertLevel.SAFE

    def build_hazard(
        self,
        class_name: str,
        confidence: float,
        box: Tuple[int, int, int, int],
    ) -> Hazard:
        pixel_width = box[2] - box[0]
        distance = self.estimate_distance_ft(class_name, pixel_width)
        return Hazard(
            class_name=class_name,
            confidence=confidence,
            box=box,
            distance_ft=distance,
            level=self.classify(distance),
        )
