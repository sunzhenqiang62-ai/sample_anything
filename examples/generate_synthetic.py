#!/usr/bin/env python3
"""Generate synthetic test images with repeated colored patches."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
IMAGE_PATH = OUTPUT_DIR / "synthetic_large.jpg"
TEMPLATE_PATH = OUTPUT_DIR / "synthetic_template.jpg"
GT_PATH = OUTPUT_DIR / "synthetic_gt.json"

PATCH_COLOR_BGR = (40, 120, 220)
PATCH_SIZE = (80, 80)
PATCH_POSITIONS = [(120, 100), (420, 280), (680, 150), (300, 450)]
TEMPLATE_INDEX = 0


def draw_patch(canvas: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    cv2.rectangle(canvas, (x, y), (x + w, y + h), PATCH_COLOR_BGR, -1)
    cv2.rectangle(canvas, (x + 8, y + 8), (x + w - 8, y + h - 8), (255, 255, 255), 2)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    w, h = PATCH_SIZE
    canvas = np.full((600, 900, 3), 230, dtype=np.uint8)
    np.random.seed(42)
    noise = np.random.randint(0, 15, canvas.shape, dtype=np.uint8)
    canvas = np.clip(canvas.astype(np.int16) - noise, 0, 255).astype(np.uint8)

    boxes = []
    for x, y in PATCH_POSITIONS:
        draw_patch(canvas, x, y, w, h)
        boxes.append({"x1": x, "y1": y, "x2": x + w, "y2": y + h})

    tx, ty = PATCH_POSITIONS[TEMPLATE_INDEX]
    template = canvas[ty : ty + h, tx : tx + w].copy()

    cv2.imwrite(str(IMAGE_PATH), canvas)
    cv2.imwrite(str(TEMPLATE_PATH), template)
    GT_PATH.write_text(
        json.dumps({"patches": boxes, "template_from": PATCH_POSITIONS[TEMPLATE_INDEX]}, indent=2),
        encoding="utf-8",
    )
    print(f"Large image:  {IMAGE_PATH}")
    print(f"Template:     {TEMPLATE_PATH}")
    print(f"Ground truth: {GT_PATH} ({len(boxes)} patches)")


if __name__ == "__main__":
    main()
