"""
Generate a synthetic dataset of circles and squares for image classification.

This script creates two subdirectories (`circle` and `square`) under the
specified output directory. Each class contains `num_samples` PNG images
of size 64x64 pixels. The shapes are drawn with random positions,
sizes and colours to introduce variation.
"""

import argparse
import os
from pathlib import Path
import cv2
import numpy as np


def random_colour() -> tuple:
    return tuple(int(x) for x in np.random.randint(50, 200, size=3))


def draw_circle(img: np.ndarray) -> None:
    h, w, _ = img.shape
    centre = (np.random.randint(20, w-20), np.random.randint(20, h-20))
    radius = np.random.randint(10, 25)
    cv2.circle(img, centre, radius, random_colour(), -1)


def draw_square(img: np.ndarray) -> None:
    h, w, _ = img.shape
    side = np.random.randint(20, 40)
    top_left = (np.random.randint(0, w - side), np.random.randint(0, h - side))
    bottom_right = (top_left[0] + side, top_left[1] + side)
    cv2.rectangle(img, top_left, bottom_right, random_colour(), -1)


def generate_images(out_dir: Path, num_samples: int) -> None:
    circle_dir = out_dir / "circle"
    square_dir = out_dir / "square"
    circle_dir.mkdir(parents=True, exist_ok=True)
    square_dir.mkdir(parents=True, exist_ok=True)
    for i in range(num_samples):
        # Circle
        img = np.ones((64, 64, 3), dtype=np.uint8) * 255
        draw_circle(img)
        cv2.imwrite(str(circle_dir / f"circle_{i:04d}.png"), img)
        # Square
        img2 = np.ones((64, 64, 3), dtype=np.uint8) * 255
        draw_square(img2)
        cv2.imwrite(str(square_dir / f"square_{i:04d}.png"), img2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic shapes dataset")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--num-samples", type=int, default=100, help="Number of images per class")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    generate_images(out_dir, args.num_samples)
    print(f"Generated {args.num_samples * 2} images in {out_dir}")


if __name__ == "__main__":
    main()