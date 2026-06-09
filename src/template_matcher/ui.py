"""Gradio web UI for template object matching."""

from __future__ import annotations

import argparse
from typing import Any

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image as PILImage

from .dinov2_matcher import DINOv2TemplateMatcher, Detection, read_thumbnail_bgr
from .visualize import draw_boxes

# Gradio and PIL reject very large images (e.g. microscopy TIFFs) by default.
PILImage.MAX_IMAGE_PIXELS = None

_matcher_cache: dict[tuple[str, str | None, int], DINOv2TemplateMatcher] = {}
_MAX_DISPLAY_LONG_EDGE = 2048


def _get_matcher(model_name: str, device: str, max_size: int) -> DINOv2TemplateMatcher:
    device_arg = None if device == "auto" else device
    key = (model_name, device_arg, max_size)
    if key not in _matcher_cache:
        _matcher_cache[key] = DINOv2TemplateMatcher(
            model_name=model_name,
            device=device_arg,
            max_size=max_size,
        )
    return _matcher_cache[key]


def _annotate_image(image_path: str, detections: list[Detection]) -> np.ndarray:
    bgr, display_scale = read_thumbnail_bgr(image_path, _MAX_DISPLAY_LONG_EDGE)

    if detections:
        if display_scale < 1.0:
            boxes = np.array(
                [
                    [
                        d.x1 * display_scale,
                        d.y1 * display_scale,
                        d.x2 * display_scale,
                        d.y2 * display_scale,
                    ]
                    for d in detections
                ],
                dtype=np.float32,
            )
        else:
            boxes = np.array([d.to_xyxy() for d in detections], dtype=np.float32)
        scores = np.array([d.score for d in detections], dtype=np.float32)
        bgr = draw_boxes(bgr, boxes, scores)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _downscale_for_display(rgb: np.ndarray, max_long_edge: int = _MAX_DISPLAY_LONG_EDGE) -> np.ndarray:
    h, w = rgb.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_long_edge:
        return rgb
    scale = max_long_edge / long_edge
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _format_detections(detections: list[Detection]) -> list[list[Any]]:
    return [
        [i, f"{d.score:.3f}", int(d.x1), int(d.y1), int(d.x2), int(d.y2)]
        for i, d in enumerate(detections, start=1)
    ]


def run_detection(
    image_path: str | None,
    template_path: str | None,
    threshold: float,
    model_name: str,
    device: str,
    nms_iou: float,
    max_size: int,
    top_k: int,
) -> tuple[np.ndarray | None, str, list[list[Any]]]:
    if not image_path:
        return None, "Upload a search image.", []
    if not template_path:
        return None, "Upload a template image.", []

    try:
        matcher = _get_matcher(model_name, device, max_size)
        detections = matcher.detect(
            image_path,
            template_path,
            threshold=threshold,
            nms_iou=nms_iou,
            top_k=top_k,
        )
        annotated = _downscale_for_display(_annotate_image(image_path, detections))
        count_text = f"# {len(detections)} matching object(s)"
        return annotated, count_text, _format_detections(detections)
    except Exception as exc:
        return None, f"**Error:** {exc}", []


def create_app() -> gr.Blocks:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"

    with gr.Blocks(title="Template Object Matcher") as app:
        gr.Markdown(
            "# Template Object Matcher\n"
            "Upload a large search image and a small template crop. "
            "The matcher finds all regions in the search image that resemble the template.\n\n"
            "Very large images are processed in overlapping tiles at native resolution "
            "so small templates stay at the correct scale."
        )

        with gr.Row():
            with gr.Column():
                image_input = gr.File(
                    label="Search image (large)",
                    file_types=["image"],
                    type="filepath",
                )
                template_input = gr.Image(
                    label="Template image (crop)",
                    type="filepath",
                    sources=["upload", "clipboard"],
                )
            with gr.Column():
                model_input = gr.Dropdown(
                    choices=["vits", "vitb", "vitl", "vitg"],
                    value="vitb",
                    label="DINOv2 model",
                )
                device_input = gr.Dropdown(
                    choices=["auto", "cpu", "cuda"],
                    value=default_device if default_device == "cuda" else "auto",
                    label="Device",
                )
                threshold_input = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.55,
                    step=0.01,
                    label="Similarity threshold",
                    info="Large tiled images often need 0.20–0.30 (scores are lower).",
                )
                nms_input = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.35,
                    step=0.01,
                    label="NMS IoU threshold",
                )
                max_size_input = gr.Slider(
                    minimum=512,
                    maximum=8192,
                    value=2048,
                    step=64,
                    label="Tile / max long edge (px)",
                    info="Tile size for huge images; also caps downscale for smaller ones.",
                )
                top_k_input = gr.Slider(
                    minimum=1,
                    maximum=500,
                    value=200,
                    step=1,
                    label="Max detections",
                )
                run_btn = gr.Button("Run detection", variant="primary")

        with gr.Row():
            count_output = gr.Markdown("Upload images and click **Run detection**.")
            result_image = gr.Image(label="Annotated result")

        detection_table = gr.Dataframe(
            headers=["#", "score", "x1", "y1", "x2", "y2"],
            label="Detections",
            interactive=False,
        )

        run_btn.click(
            fn=run_detection,
            inputs=[
                image_input,
                template_input,
                threshold_input,
                model_input,
                device_input,
                nms_input,
                max_size_input,
                top_k_input,
            ],
            outputs=[result_image, count_output, detection_table],
        )

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch the template matching web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    args = parser.parse_args(argv)

    app = create_app()
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
