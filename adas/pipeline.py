"""The ADAS processing pipeline.

Ties together detection, distance estimation, lane detection and the radar
overlay into a single per-frame step, and exposes a frame generator that the
web server (or a local display loop) can consume.
"""

import time
from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .detector import JetsonDetector
from .distance import AlertLevel, DistanceEstimator, Hazard
from .lane import LaneDetector
from .radar import RadarOverlay


class ADASPipeline:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.detector = JetsonDetector(self.config)
        self.estimator = DistanceEstimator(self.config)
        self.lane = LaneDetector(self.config)
        self.radar = RadarOverlay(self.config)
        self._fps_window = deque(maxlen=30)

    # --- per-frame processing -------------------------------------------
    def process_frame(self) -> Optional[Tuple[np.ndarray, List[Hazard]]]:
        """Capture and fully annotate one frame.

        Returns ``(bgr_frame, hazards)`` or ``None`` when the source ends.
        """
        start = time.time()

        cuda_img = self.detector.capture()
        if cuda_img is None:
            return None

        detections = self.detector.detect(cuda_img)
        frame = self.detector.to_bgr(cuda_img)

        if self.config.enable_lane_detection:
            self.lane.annotate(frame)

        hazards: List[Hazard] = []
        if self.config.enable_distance_alerts:
            for class_name, confidence, box in detections:
                hazards.append(self.estimator.build_hazard(class_name, confidence, box))
        else:
            # Still draw plain boxes when distance alerts are disabled.
            for class_name, confidence, box in detections:
                hazards.append(
                    Hazard(class_name, confidence, box, float("inf"), AlertLevel.SAFE)
                )

        for hz in hazards:
            self._draw_hazard(frame, hz)

        if self.config.enable_radar_overlay:
            self.radar.draw(frame, hazards)

        self._fps_window.append(time.time() - start)
        self._draw_hud(frame, hazards)

        return frame, hazards

    def frames(self):
        """Yield annotated BGR frames until the source stops streaming."""
        while self.detector.is_streaming():
            result = self.process_frame()
            if result is None:
                break
            yield result[0]

    # --- drawing helpers -------------------------------------------------
    def _draw_hazard(self, frame: np.ndarray, hz: Hazard) -> None:
        l, t, r, b = hz.box
        color = hz.level.color_bgr
        cv2.rectangle(frame, (l, t), (r, b), color, 2)

        if self.config.enable_distance_alerts and hz.distance_ft != float("inf"):
            label = f"{hz.class_name.upper()} {hz.distance_ft:.0f}ft"
        else:
            label = f"{hz.class_name.upper()} {hz.confidence * 100:.0f}%"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (l, t - th - 8), (l + tw, t), color, -1)
        cv2.putText(
            frame, label, (l, t - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )

    def _draw_hud(self, frame: np.ndarray, hazards: List[Hazard]) -> None:
        h, w = frame.shape[:2]
        closest = min(hazards, key=lambda x: x.distance_ft, default=None)

        # Top status bar.
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        if self.config.show_fps:
            cv2.putText(
                frame, f"FPS: {self.avg_fps:.1f}", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )

        cv2.putText(
            frame, f"Hazards: {len(hazards)}", (140, 27),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )

        if closest and closest.distance_ft != float("inf"):
            status = f"Closest: {closest.distance_ft:.0f}ft {closest.level.value}"
            cv2.putText(
                frame, status, (w - 360, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, closest.level.color_bgr, 2,
            )

        # Full-width banner for a CRITICAL hazard.
        if closest and closest.level is AlertLevel.CRITICAL:
            banner = f"!! COLLISION RISK: {closest.class_name.upper()} {closest.distance_ft:.0f}FT !!"
            (tw, _), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
            x = max((w - tw) // 2, 10)
            cv2.putText(
                frame, banner, (x, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3,
            )

    @property
    def avg_fps(self) -> float:
        if not self._fps_window:
            return 0.0
        avg = sum(self._fps_window) / len(self._fps_window)
        return 1.0 / avg if avg > 0 else 0.0
