"""Command-line interface for template matching."""

from __future__ import annotations

import argparse
from pathlib import Path

from .dinov2_matcher import DINOv2TemplateMatcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find template objects in an image using DINOv2 feature matching.",
    )
    parser.add_argument("--image", "-i", required=True, help="Path to the large search image")
    parser.add_argument("--template", "-t", required=True, help="Path to the template crop")
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output image path (default: <image>_matched.jpg)",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Output JSON path (default: <image>_matched.json)",
    )
    parser.add_argument(
        "--model",
        default="vitb",
        choices=["vits", "vitb", "vitl", "vitg"],
        help="DINOv2 model size (default: vitb)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="Similarity threshold in [0, 1] (default: 0.55)",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.35,
        help="NMS IoU threshold (default: 0.35)",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=2048,
        help="Tile size / max long edge for downscaling (default: 2048; huge images use tiling)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device: cuda or cpu (default: auto)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=200,
        help="Maximum number of detections to keep (default: 200)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    image_path = Path(args.image)
    template_path = Path(args.template)
    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")
    if not template_path.is_file():
        parser.error(f"Template not found: {template_path}")

    output_path = Path(args.output) if args.output else image_path.with_name(f"{image_path.stem}_matched.jpg")
    json_path = Path(args.json_path) if args.json_path else image_path.with_name(f"{image_path.stem}_matched.json")

    matcher = DINOv2TemplateMatcher(
        model_name=args.model,
        device=args.device,
        max_size=args.max_size,
    )
    detections = matcher.detect(
        image_path,
        template_path,
        threshold=args.threshold,
        nms_iou=args.nms_iou,
        top_k=args.top_k,
    )

    matcher.draw_detections(image_path, detections, output_path)
    matcher.save_json(detections, json_path)

    print(f"Found {len(detections)} detection(s)")
    print(f"Output image: {output_path}")
    print(f"Output JSON:  {json_path}")
    return 0
