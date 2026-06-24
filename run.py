#!/usr/bin/env python3
"""Custom-ADAS entry point.

Examples
--------
Stream to the browser (default) from a CSI camera::

    python3 run.py

Use a USB camera and a different port::

    python3 run.py --camera /dev/video0 --port 5000

Show a local window instead of web streaming::

    python3 run.py --display local

Disable a feature::

    python3 run.py --no-lane --no-radar
"""

import argparse

from adas.config import Config


def build_config(args: argparse.Namespace) -> Config:
    return Config(
        camera=args.camera,
        model=args.model,
        confidence_threshold=args.threshold,
        focal_length_px=args.focal_length,
        flip_method=args.flip,
        web_host=args.host,
        web_port=args.port,
        enable_lane_detection=not args.no_lane,
        enable_radar_overlay=not args.no_radar,
        enable_distance_alerts=not args.no_alerts,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Custom-ADAS for Jetson Nano")
    p.add_argument("--camera", default="csi://0",
                   help="video source URI (csi://0, /dev/video0, rtsp://..., file.mp4)")
    p.add_argument("--model", default="ssd-mobilenet-v2",
                   help="detectNet model name")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="detection confidence threshold")
    p.add_argument("--focal-length", type=float, default=700.0,
                   help="camera focal length in pixels (calibrate per camera)")
    p.add_argument("--flip", type=int, default=0,
                   help="gstreamer flip-method (2 = rotate 180 for upside-down CSI)")
    p.add_argument("--display", choices=["web", "local"], default="web",
                   help="web = MJPEG server (default), local = OpenCV window")
    p.add_argument("--host", default="0.0.0.0", help="web server host")
    p.add_argument("--port", type=int, default=8000, help="web server port")
    p.add_argument("--no-lane", action="store_true", help="disable lane detection")
    p.add_argument("--no-radar", action="store_true", help="disable radar overlay")
    p.add_argument("--no-alerts", action="store_true", help="disable distance alerts")
    return p.parse_args()


def run_local(config: Config) -> None:
    """Render the feed to a local OpenCV window (requires a display)."""
    import cv2
    from adas.pipeline import ADASPipeline

    pipeline = ADASPipeline(config)
    print("Press 'q' to quit.")
    for frame in pipeline.frames():
        cv2.imshow("Custom-ADAS", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def main() -> int:
    args = parse_args()
    config = build_config(args)

    if args.display == "local":
        run_local(config)
    else:
        from adas.web import run_server
        print(f"Streaming ADAS feed at http://{config.web_host}:{config.web_port}/")
        run_server(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
