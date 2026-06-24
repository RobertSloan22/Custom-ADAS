"""Thin wrapper around the Jetson ``detectNet`` inference engine.

This module is the only place that touches the ``jetson-inference`` /
``jetson-utils`` libraries, so the rest of the pipeline stays pure
OpenCV/NumPy and is easy to reason about.

Requires a Jetson device with jetson-inference installed:
    https://github.com/dusty-nv/jetson-inference
"""

from typing import List, Optional, Tuple

import numpy as np

from .config import Config

# jetson-inference renamed its Python modules over time. Support both so the
# package works on older and newer JetPack installs.
try:  # newer (jetson-inference >= 2021)
    from jetson_inference import detectNet
    from jetson_utils import (
        videoSource,
        cudaToNumpy,
        cudaDeviceSynchronize,
    )
except ImportError:  # pragma: no cover - legacy fallback
    from jetson.inference import detectNet
    from jetson.utils import (
        videoSource,
        cudaToNumpy,
        cudaDeviceSynchronize,
    )


# gstreamer flip-method int -> jetson-inference --input-flip option name.
_FLIP_MAP = {
    0: "none",
    1: "counterclockwise",
    2: "rotate-180",
    3: "clockwise",
    4: "horizontal",
    6: "vertical",
}


class Detection(Tuple):
    """Lightweight detection record: (class_name, confidence, box)."""


class JetsonDetector:
    """Captures frames and runs detectNet object detection on the Jetson GPU."""

    def __init__(self, config: Config):
        self.config = config
        self.net = detectNet(config.model, threshold=config.confidence_threshold)

        argv = [
            f"--input-width={config.capture_width}",
            f"--input-height={config.capture_height}",
        ]
        flip = _FLIP_MAP.get(config.flip_method)
        if flip and flip != "none":
            argv.append(f"--input-flip={flip}")

        self.camera = videoSource(config.camera, argv=argv)

    # --- capture ---------------------------------------------------------
    def capture(self):
        """Capture one CUDA frame, or ``None`` if the source timed out."""
        return self.camera.Capture()

    def is_streaming(self) -> bool:
        return self.camera.IsStreaming()

    # --- detection -------------------------------------------------------
    def detect(self, cuda_img) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
        """Run detection on a CUDA image.

        Returns a list of ``(class_name, confidence, (l, t, r, b))`` tuples,
        filtered to the configured hazard classes. ``overlay='none'`` keeps the
        frame clean so we can draw our own annotations downstream.
        """
        raw = self.net.Detect(cuda_img, overlay="none")
        results = []
        for det in raw:
            class_name = self.net.GetClassDesc(det.ClassID)
            if class_name not in self.config.hazard_classes:
                continue
            box = (int(det.Left), int(det.Top), int(det.Right), int(det.Bottom))
            results.append((class_name, float(det.Confidence), box))
        return results

    def get_network_fps(self) -> float:
        """Inference FPS as measured by detectNet (1000 / GetNetworkTime ms)."""
        ms = self.net.GetNetworkTime()
        return 1000.0 / ms if ms > 0 else 0.0

    # --- frame conversion ------------------------------------------------
    @staticmethod
    def to_bgr(cuda_img) -> np.ndarray:
        """Convert a CUDA (RGB) image to a contiguous BGR NumPy array for cv2."""
        cudaDeviceSynchronize()
        rgb = cudaToNumpy(cuda_img)
        # cudaToNumpy shares GPU-mapped memory; copy + channel swap to BGR.
        return np.ascontiguousarray(rgb[:, :, ::-1])
