"""Lane-line detection via HSV colour masking, Canny edges and Hough lines.

This is a classic, lightweight pipeline (no neural net) intended to give the
driver lane-position context. It works best on clearly painted lane markings
in good lighting; tune the HSV range and Canny thresholds in ``Config`` for
your camera and environment.
"""

import cv2
import numpy as np

from .config import Config


class LaneDetector:
    def __init__(self, config: Config):
        self.config = config

    def _region_of_interest(self, img: np.ndarray) -> np.ndarray:
        """Mask everything outside a forward-facing triangular ROI."""
        height, width = img.shape[:2]
        polygon = np.array(
            [[(0, height), (width, height), (width // 2, height // 2)]],
            dtype=np.int32,
        )
        mask = np.zeros_like(img)
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(img, mask)

    def detect_lines(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the Hough line segments found in the frame (may be empty)."""
        cfg = self.config
        blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(
            hsv,
            np.array(cfg.lane_hsv_lower),
            np.array(cfg.lane_hsv_upper),
        )
        edges = cv2.Canny(mask, cfg.canny_low, cfg.canny_high)
        roi = self._region_of_interest(edges)

        lines = cv2.HoughLinesP(
            roi,
            1,
            np.pi / 180,
            cfg.hough_threshold,
            maxLineGap=cfg.hough_max_line_gap,
        )
        return lines if lines is not None else np.empty((0, 1, 4), dtype=np.int32)

    def annotate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw detected lane lines onto ``frame_bgr`` in place and return it."""
        lines = self.detect_lines(frame_bgr)
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 4)
        return frame_bgr
