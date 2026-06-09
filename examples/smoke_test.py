#!/usr/bin/env python3
"""Smoke test: generate synthetic data and run template matching."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import generate_synthetic  # noqa: E402
from template_matcher import DINOv2TemplateMatcher  # noqa: E402

GT_PATH = generate_synthetic.GT_PATH
IMAGE_PATH = generate_synthetic.IMAGE_PATH
OUTPUT_DIR = generate_synthetic.OUTPUT_DIR
TEMPLATE_PATH = generate_synthetic.TEMPLATE_PATH


def box_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def main() -> int:
    print("=== Step 1: generate synthetic images ===")
    generate_synthetic.main()

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_boxes = [p for p in gt["patches"]]

    print("\n=== Step 2: run DINOv2 template matching (vits, cpu) ===")
    matcher = DINOv2TemplateMatcher(model_name="vits", device="cpu", max_size=1024)
    detections = matcher.detect(
        IMAGE_PATH,
        TEMPLATE_PATH,
        threshold=0.45,
        nms_iou=0.3,
    )

    out_img = OUTPUT_DIR / "synthetic_matched.jpg"
    out_json = OUTPUT_DIR / "synthetic_matched.json"
    matcher.draw_detections(IMAGE_PATH, detections, out_img)
    matcher.save_json(detections, out_json)

    print(f"Detections: {len(detections)}")
    print(f"Output image: {out_img}")
    print(f"Output JSON:  {out_json}")

    matched_gt = 0
    for gt_box in gt_boxes:
        gt_xyxy = [gt_box["x1"], gt_box["y1"], gt_box["x2"], gt_box["y2"]]
        for det in detections:
            if box_iou(gt_xyxy, det.to_xyxy()) >= 0.3:
                matched_gt += 1
                break

    min_expected = max(2, len(gt_boxes) - 1)
    print(f"\nGround-truth patches: {len(gt_boxes)}, matched (IoU>=0.3): {matched_gt}")

    if matched_gt >= min_expected:
        print("SMOKE TEST PASSED")
        return 0

    print(f"SMOKE TEST FAILED: expected at least {min_expected} matches, got {matched_gt}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
