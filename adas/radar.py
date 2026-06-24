"""Heads-up "radar" proximity overlay.

Draws concentric range arcs anchored at the bottom-centre of the frame
(the ego-vehicle position) and plots each hazard as a blip whose radial
distance and colour reflect its estimated proximity. Gives an at-a-glance
sense of where threats are relative to the vehicle.
"""

import math
from typing import List

import cv2
import numpy as np

from .config import Config
from .distance import Hazard


class RadarOverlay:
    def __init__(self, config: Config):
        self.config = config

    def draw(self, frame_bgr: np.ndarray, hazards: List[Hazard]) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        origin = (w // 2, h - 10)
        max_radius = int(h * 0.45)
        max_range_ft = self.config.caution_distance_ft

        overlay = frame_bgr.copy()

        # Concentric range rings (caution / warning / critical bands).
        rings = [
            (self.config.caution_distance_ft, (0, 255, 255)),
            (self.config.warning_distance_ft, (0, 165, 255)),
            (self.config.critical_distance_ft, (0, 0, 255)),
        ]
        for range_ft, color in rings:
            radius = int(max_radius * (range_ft / max_range_ft))
            cv2.ellipse(overlay, origin, (radius, radius), 0, 180, 360, color, 2)

        # Plot hazards as blips.
        for hz in hazards:
            cx = (hz.box[0] + hz.box[2]) // 2
            # Horizontal offset of the blip mirrors the hazard's screen x.
            dx = int((cx - origin[0]) * 0.5)
            clamped = min(hz.distance_ft, max_range_ft)
            radius = int(max_radius * (clamped / max_range_ft))
            angle = math.atan2(radius, dx) if dx else math.pi / 2
            bx = int(origin[0] + radius * math.cos(angle) * (1 if dx >= 0 else -1))
            by = int(origin[1] - radius * math.sin(angle))
            cv2.circle(overlay, (bx, by), 6, hz.level.color_bgr, -1)

        cv2.addWeighted(overlay, 0.45, frame_bgr, 0.55, 0, frame_bgr)
        return frame_bgr
