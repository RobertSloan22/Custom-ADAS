#!/usr/bin/env python3
"""Compute the camera focal length (in pixels) for distance estimation.

Distance estimation uses the pinhole model:

    distance = (real_width * focal_length) / pixel_width

To find ``focal_length`` for your camera, do a one-time calibration:

  1. Place an object of known width at a known distance from the camera.
  2. Measure the object's width in the image, in pixels (the bounding-box
     width reported by detectNet works well).
  3. Run this script with those three numbers.

Example: a car (6 ft wide) placed 30 ft away appears 140 px wide:

    python3 scripts/calibrate_focal_length.py --real-width 6 --distance 30 --pixel-width 140

Put the resulting value into Config.focal_length_px (or pass --focal-length to run.py).
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description="Focal-length calibration helper")
    p.add_argument("--real-width", type=float, required=True,
                   help="real-world width of the reference object (feet)")
    p.add_argument("--distance", type=float, required=True,
                   help="real-world distance to the reference object (feet)")
    p.add_argument("--pixel-width", type=float, required=True,
                   help="measured width of the object in the image (pixels)")
    args = p.parse_args()

    focal_length = (args.pixel_width * args.distance) / args.real_width
    print(f"focal_length_px = {focal_length:.1f}")
    print("Set Config.focal_length_px to this value (or pass --focal-length to run.py).")


if __name__ == "__main__":
    main()
