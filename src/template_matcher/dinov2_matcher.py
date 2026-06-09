"""DINOv2-based template matching via feature correlation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import maximum_filter
from torchvision import transforms

from .nms import nms
from .visualize import draw_boxes, save_image

PathLike = Union[str, Path]

MODEL_MAP = {
    "vits": "dinov2_vits14",
    "vitb": "dinov2_vitb14",
    "vitl": "dinov2_vitl14",
    "vitg": "dinov2_vitg14",
}

PATCH_SIZE = 14
MIN_TEMPLATE_PX = PATCH_SIZE * 2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_bgr(path: PathLike) -> np.ndarray:
    """Read an image as BGR, using OpenCV with a PIL fallback for unsupported formats."""
    path = Path(path)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is not None:
        return bgr

    return _read_region_bgr(path, 0, 0, *_image_size(path))


def read_thumbnail_bgr(path: PathLike, max_long_edge: int) -> tuple[np.ndarray, float]:
    """Return a BGR preview and the scale factor relative to the original image."""
    path = Path(path)
    orig_w, orig_h = _image_size(path)
    long_edge = max(orig_h, orig_w)
    scale = min(1.0, max_long_edge / long_edge)
    if scale >= 1.0:
        return read_bgr(path), 1.0

    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as img:
            img.thumbnail(
                (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
                Image.Resampling.LANCZOS,
            )
            rgb = np.array(img.convert("RGB"))
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    actual_scale = bgr.shape[1] / orig_w
    return bgr, actual_scale


def _image_size(path: Path) -> tuple[int, int]:
    """Return (width, height) without decoding the full image."""
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as img:
            return img.size
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


def _read_region_bgr(path: Path, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Read a rectangular region as BGR via PIL (memory-safe for huge images)."""
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as img:
            region = img.crop((x, y, x + w, y + h))
            rgb = np.array(region.convert("RGB"))
    except OSError as exc:
        raise FileNotFoundError(f"Could not read image: {path}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    def to_xyxy(self) -> list[int]:
        return [int(self.x1), int(self.y1), int(self.x2), int(self.y2)]


class DINOv2TemplateMatcher:
    """Find objects in a large image that match a template crop using DINOv2 features."""

    def __init__(
        self,
        model_name: str = "vitb",
        device: str | None = None,
        max_size: int = 2048,
    ) -> None:
        if model_name not in MODEL_MAP:
            raise ValueError(f"Unknown model {model_name!r}; choose from {list(MODEL_MAP)}")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.max_size = max_size
        self.model_name = model_name

        hub_name = MODEL_MAP[model_name]
        self.model = torch.hub.load("facebookresearch/dinov2", hub_name)
        self.model.eval().to(self.device)

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def detect(
        self,
        image: PathLike,
        template: PathLike,
        threshold: float = 0.55,
        nms_iou: float = 0.35,
        top_k: int = 200,
        peak_distance: int = 1,
    ) -> list[Detection]:
        """Return detections whose feature similarity exceeds *threshold*."""
        image_path = Path(image)
        template_path = Path(template)

        tpl_bgr = read_bgr(template_path)
        tpl_h, tpl_w = tpl_bgr.shape[:2]

        orig_w, orig_h = _image_size(image_path)
        if tpl_w > orig_w or tpl_h > orig_h:
            raise ValueError("Template must not be larger than the search image.")

        if self._should_use_tiling(orig_h, orig_w, tpl_h, tpl_w):
            return self._detect_tiled(
                image_path,
                tpl_bgr,
                orig_h,
                orig_w,
                threshold,
                nms_iou,
                top_k,
                peak_distance,
            )

        image_rgb, image_scale, _, _ = self._prepare_rgb_from_bgr(
            read_bgr(image_path),
            scale=None,
        )
        template_rgb, _, _, _ = self._prepare_rgb_from_bgr(
            tpl_bgr,
            scale=image_scale,
        )

        if template_rgb.shape[0] > image_rgb.shape[0] or template_rgb.shape[1] > image_rgb.shape[1]:
            raise ValueError("Template must not be larger than the search image.")

        return self._match_arrays(
            image_rgb,
            template_rgb,
            None,
            image_scale,
            orig_h,
            orig_w,
            0.0,
            0.0,
            threshold,
            nms_iou,
            top_k,
            peak_distance,
        )

    def draw_detections(
        self,
        image: PathLike,
        detections: Sequence[Detection],
        output: PathLike,
    ) -> None:
        """Draw boxes on *image* and save to *output*."""
        bgr = read_bgr(image)

        if detections:
            boxes = np.array([d.to_xyxy() for d in detections], dtype=np.float32)
            scores = np.array([d.score for d in detections], dtype=np.float32)
            bgr = draw_boxes(bgr, boxes, scores)

        save_image(Path(output), bgr)

    def save_json(self, detections: Sequence[Detection], output: PathLike) -> None:
        """Save detections as JSON."""
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "count": len(detections),
            "detections": [asdict(d) for d in detections],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _should_use_tiling(
        self,
        orig_h: int,
        orig_w: int,
        tpl_h: int,
        tpl_w: int,
    ) -> bool:
        """Tile when global downscale would shrink the template below usable size."""
        long_edge = max(orig_h, orig_w)
        if long_edge <= self.max_size:
            return False

        scale = self.max_size / long_edge
        scaled_tpl_min = min(tpl_h, tpl_w) * scale
        return scaled_tpl_min < MIN_TEMPLATE_PX

    def _detect_tiled(
        self,
        image_path: Path,
        tpl_bgr: np.ndarray,
        orig_h: int,
        orig_w: int,
        threshold: float,
        nms_iou: float,
        top_k: int,
        peak_distance: int,
    ) -> list[Detection]:
        tpl_h, tpl_w = tpl_bgr.shape[:2]
        template_rgb, _, _, _ = self._prepare_rgb_from_bgr(tpl_bgr, scale=1.0)
        template_feat = self._extract_features(self._to_tensor(template_rgb))

        tile_size = self.max_size
        overlap = max(tpl_h, tpl_w, PATCH_SIZE) * 2
        stride = max(PATCH_SIZE, tile_size - overlap)

        all_boxes: list[list[float]] = []
        all_scores: list[float] = []

        y0 = 0
        while y0 < orig_h:
            x0 = 0
            th = min(tile_size, orig_h - y0)
            while x0 < orig_w:
                tw = min(tile_size, orig_w - x0)
                tile_bgr = _read_region_bgr(image_path, x0, y0, tw, th)
                tile_rgb, tile_scale, _, _ = self._prepare_rgb_from_bgr(tile_bgr, scale=1.0)

                if (
                    template_rgb.shape[0] <= tile_rgb.shape[0]
                    and template_rgb.shape[1] <= tile_rgb.shape[1]
                ):
                    tile_dets = self._match_arrays(
                        tile_rgb,
                        template_rgb,
                        template_feat,
                        tile_scale,
                        th,
                        tw,
                        float(x0),
                        float(y0),
                        threshold,
                        nms_iou,
                        top_k,
                        peak_distance,
                        apply_nms=False,
                    )
                    for det in tile_dets:
                        all_boxes.append([det.x1, det.y1, det.x2, det.y2])
                        all_scores.append(det.score)

                if x0 + tw >= orig_w:
                    break
                x0 += stride
            if y0 + th >= orig_h:
                break
            y0 += stride

        if not all_boxes:
            return []

        boxes_arr = np.array(all_boxes, dtype=np.float32)
        scores_arr = np.array(all_scores, dtype=np.float32)
        keep = nms(boxes_arr, scores_arr, iou_threshold=nms_iou)

        detections: list[Detection] = []
        for idx in keep[:top_k]:
            x1, y1, x2, y2 = boxes_arr[idx]
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    score=float(scores_arr[idx]),
                )
            )

        detections.sort(key=lambda d: d.score, reverse=True)
        return detections

    def _prepare_rgb_from_bgr(
        self,
        bgr: np.ndarray,
        scale: float | None,
    ) -> tuple[np.ndarray, float, int, int]:
        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        if scale is None:
            scale = min(1.0, self.max_size / max(h, w))

        if scale < 1.0:
            new_w = max(PATCH_SIZE, int(round(w * scale)))
            new_h = max(PATCH_SIZE, int(round(h * scale)))
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scale = new_w / w
        else:
            scale = 1.0

        h, w = rgb.shape[:2]
        new_h = max(PATCH_SIZE, (h // PATCH_SIZE) * PATCH_SIZE)
        new_w = max(PATCH_SIZE, (w // PATCH_SIZE) * PATCH_SIZE)
        if new_h != h or new_w != w:
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return rgb, scale, orig_h, orig_w

    def _match_arrays(
        self,
        image_rgb: np.ndarray,
        template_rgb: np.ndarray,
        template_feat: torch.Tensor | None,
        image_scale: float,
        region_h: int,
        region_w: int,
        offset_x: float,
        offset_y: float,
        threshold: float,
        nms_iou: float,
        top_k: int,
        peak_distance: int,
        apply_nms: bool = True,
    ) -> list[Detection]:
        image_feat = self._extract_features(self._to_tensor(image_rgb))
        if template_feat is None:
            template_feat = self._extract_features(self._to_tensor(template_rgb))

        response = self._correlate(image_feat, template_feat)
        response_map = response.squeeze().cpu().numpy()

        peaks = self._find_peaks(response_map, threshold, peak_distance)
        if len(peaks) == 0:
            return []

        tpl_proc_h, tpl_proc_w = template_rgb.shape[:2]

        boxes: list[list[float]] = []
        scores: list[float] = []
        for py, px, score in peaks:
            x1 = px * PATCH_SIZE
            y1 = py * PATCH_SIZE
            x2 = x1 + tpl_proc_w
            y2 = y1 + tpl_proc_h

            x1 = x1 / image_scale + offset_x
            y1 = y1 / image_scale + offset_y
            x2 = x2 / image_scale + offset_x
            y2 = y2 / image_scale + offset_y

            x1 = max(offset_x, min(x1, offset_x + region_w - 1))
            y1 = max(offset_y, min(y1, offset_y + region_h - 1))
            x2 = max(x1 + 1, min(x2, offset_x + region_w))
            y2 = max(y1 + 1, min(y2, offset_y + region_h))

            boxes.append([x1, y1, x2, y2])
            scores.append(score)

        if not apply_nms:
            detections = [
                Detection(x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=s)
                for b, s in zip(boxes, scores)
            ]
            detections.sort(key=lambda d: d.score, reverse=True)
            return detections

        boxes_arr = np.array(boxes, dtype=np.float32)
        scores_arr = np.array(scores, dtype=np.float32)
        keep = nms(boxes_arr, scores_arr, iou_threshold=nms_iou)

        detections = []
        for idx in keep[:top_k]:
            x1, y1, x2, y2 = boxes_arr[idx]
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    score=float(scores_arr[idx]),
                )
            )

        detections.sort(key=lambda d: d.score, reverse=True)
        return detections

    def _to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        tensor = self.transform(Image.fromarray(rgb))
        return tensor.unsqueeze(0).to(self.device)

    def _extract_features(self, tensor: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model.forward_features(tensor)
            patch_tokens = features["x_norm_patchtokens"]

        _, num_patches, _ = patch_tokens.shape
        _, _, h, w = tensor.shape
        feat_h = h // PATCH_SIZE
        feat_w = w // PATCH_SIZE
        if feat_h * feat_w != num_patches:
            raise RuntimeError(
                f"Unexpected patch grid: {feat_h}x{feat_w} != {num_patches} tokens"
            )

        return patch_tokens.reshape(1, feat_h, feat_w, -1).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _correlate(image_feat: torch.Tensor, template_feat: torch.Tensor) -> torch.Tensor:
        image_norm = F.normalize(image_feat, dim=1)
        template_norm = F.normalize(template_feat, dim=1)
        kh, kw = template_norm.shape[2], template_norm.shape[3]
        kernel = template_norm.reshape(1, template_norm.shape[1], kh, kw)
        response = F.conv2d(image_norm, kernel)
        response = response / (kh * kw)
        return response

    @staticmethod
    def _find_peaks(
        response: np.ndarray,
        threshold: float,
        min_distance: int,
    ) -> list[tuple[int, int, float]]:
        if response.size == 0:
            return []

        size = max(1, 2 * min_distance + 1)
        max_map = maximum_filter(response, size=size, mode="nearest")
        mask = (response >= threshold) & (response == max_map)
        ys, xs = np.where(mask)
        peaks = [(int(y), int(x), float(response[y, x])) for y, x in zip(ys, xs)]
        peaks.sort(key=lambda item: item[2], reverse=True)
        return peaks
