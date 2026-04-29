from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np
from PIL import Image

from coast.datasets import SampleEntry


def resolve_mask_path(dataset_root: Path, dataset: str, split: str) -> Path | None:
    for candidate in (
        dataset_root / "video_datas" / dataset / split / "mask_dict.pkl",
        dataset_root / "video_datas" / dataset / split / "mask_dict.json",
    ):
        if candidate.is_file():
            return candidate
    return None


def load_mask_dict(path: Path) -> dict[Any, Any]:
    if path.suffix == ".pkl":
        with path.open("rb") as handle:
            return pickle.load(handle)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    raise ValueError(f"Unsupported mask_dict extension: {path}")


def load_gt_resources(datasets: Sequence[str], dataset_root: Path, split: str) -> dict[str, dict[str, Any]]:
    resources: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        mask_path = resolve_mask_path(dataset_root, dataset, split)
        if mask_path is not None:
            resources[dataset] = {"mask_dict": load_mask_dict(mask_path)}
    return resources


def _fetch_mask_sequence(mask_dict: dict[Any, Any], anno_id: int | str) -> list[Any]:
    for key in (anno_id, str(anno_id), int(anno_id)):
        if key in mask_dict:
            return list(mask_dict[key])
    raise KeyError(f"Anno id {anno_id} missing from mask_dict")


def _decode_counts_list_rle(rle: dict[str, Any]) -> np.ndarray:
    height, width = [int(item) for item in rle["size"]]
    counts = [int(item) for item in rle["counts"]]
    values: list[int] = []
    value = 0
    for count in counts:
        values.extend([value] * count)
        value = 1 - value
    total = height * width
    if len(values) < total:
        values.extend([0] * (total - len(values)))
    return np.array(values[:total], dtype=np.uint8).reshape((height, width), order="F")


def decode_rle(rle: dict[str, Any]) -> np.ndarray:
    counts = rle.get("counts")
    if isinstance(counts, list):
        return _decode_counts_list_rle(rle)
    try:
        from pycocotools import mask as mask_utils
    except Exception as exc:  # pragma: no cover - optional real-dataset dependency
        raise RuntimeError("Compressed RLE masks require pycocotools. Run `uv sync --group dev`.") from exc
    payload = dict(rle)
    if isinstance(payload.get("counts"), str):
        payload["counts"] = payload["counts"].encode("ascii")
    return mask_utils.decode(payload).astype(np.uint8)


def build_ground_truth(sample: SampleEntry, gt_resource: dict[str, Any] | None) -> np.ndarray | None:
    if not gt_resource or not sample.anno_ids:
        return None
    mask_dict = gt_resource.get("mask_dict")
    if mask_dict is None:
        return None
    try:
        sequences = [_fetch_mask_sequence(mask_dict, anno_id) for anno_id in sample.anno_ids]
    except KeyError:
        return None
    height = width = None
    for sequence in sequences:
        for entry in sequence:
            if entry:
                height, width = [int(item) for item in entry["size"]]
                break
        if height is not None:
            break
    if height is None or width is None:
        return None
    gt = np.zeros((len(sample.frame_names), height, width), dtype=np.uint8)
    for frame_idx in range(len(sample.frame_names)):
        for sequence in sequences:
            if frame_idx >= len(sequence) or not sequence[frame_idx]:
                continue
            gt[frame_idx] |= decode_rle(sequence[frame_idx]).astype(np.uint8)
    return gt


def resize_volume_nearest(volume: np.ndarray, height: int, width: int) -> np.ndarray:
    if volume.shape[1:] == (height, width):
        return volume.astype(np.uint8)
    resized = []
    for mask in volume:
        resized.append(np.array(Image.fromarray(mask.astype(np.uint8)).resize((width, height), Image.NEAREST)))
    return np.stack(resized, axis=0).astype(np.uint8)


def db_eval_iou(annotation: np.ndarray, segmentation: np.ndarray, void_pixels: np.ndarray | None = None) -> np.ndarray | float:
    if annotation.shape != segmentation.shape:
        raise ValueError(f"Annotation({annotation.shape}) and segmentation:{segmentation.shape} dimensions do not match.")
    annotation = annotation.astype(bool)
    segmentation = segmentation.astype(bool)
    if void_pixels is None:
        void_pixels = np.zeros_like(segmentation, dtype=bool)
    else:
        if annotation.shape != void_pixels.shape:
            raise ValueError(f"Annotation({annotation.shape}) and void pixels:{void_pixels.shape} dimensions do not match.")
        void_pixels = void_pixels.astype(bool)
    intersection = np.sum((segmentation & annotation) & np.logical_not(void_pixels), axis=(-2, -1))
    union = np.sum((segmentation | annotation) & np.logical_not(void_pixels), axis=(-2, -1))
    jaccard = np.ones_like(union, dtype=float)
    valid = union > 0
    if np.any(valid):
        jaccard[valid] = intersection[valid] / union[valid]
    if jaccard.ndim == 0:
        return float(jaccard)
    return jaccard


def db_eval_boundary(
    annotation: np.ndarray,
    segmentation: np.ndarray,
    void_pixels: np.ndarray | None = None,
    bound_th: float = 0.008,
) -> np.ndarray | float:
    if annotation.shape != segmentation.shape:
        raise ValueError(f"Annotation({annotation.shape}) and segmentation:{segmentation.shape} dimensions do not match.")
    if void_pixels is not None and annotation.shape != void_pixels.shape:
        raise ValueError(f"Annotation({annotation.shape}) and void pixels:{void_pixels.shape} dimensions do not match.")
    if annotation.ndim == 3:
        results = np.zeros(annotation.shape[0], dtype=float)
        for frame_id in range(annotation.shape[0]):
            void_frame = None if void_pixels is None else void_pixels[frame_id]
            results[frame_id] = _boundary_f_measure(segmentation[frame_id], annotation[frame_id], void_frame, bound_th)
        return results
    if annotation.ndim == 2:
        return _boundary_f_measure(segmentation, annotation, void_pixels, bound_th)
    raise ValueError(f"db_eval_boundary does not support tensors with {annotation.ndim} dimensions")


def _disk(radius: float) -> np.ndarray:
    radius_int = int(math.ceil(float(radius)))
    axis = np.arange(-radius_int, radius_int + 1)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return ((xx * xx + yy * yy) <= radius_int * radius_int).astype(np.uint8)


def _dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    kernel = _disk(radius)
    try:
        import cv2

        return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    except Exception:  # pragma: no cover - fallback for minimal envs
        radius_int = kernel.shape[0] // 2
        padded = np.pad(mask.astype(bool), radius_int)
        out = np.zeros_like(mask, dtype=bool)
        active = np.argwhere(kernel > 0)
        for dy, dx in active:
            out |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
        return out


def _seg2bmap(seg: np.ndarray, width: int | None = None, height: int | None = None) -> np.ndarray:
    seg = seg.astype(bool)
    if np.atleast_3d(seg).shape[2] != 1:
        raise ValueError("Expected a 2D mask or single-channel mask")
    width = seg.shape[1] if width is None else width
    height = seg.shape[0] if height is None else height
    h, w = seg.shape[:2]
    ar1 = float(width) / float(height)
    ar2 = float(w) / float(h)
    if width > w or height > h or abs(ar1 - ar2) > 0.01:
        raise ValueError(f"Cannot convert {w}x{h} seg to {width}x{height} bmap.")
    east = np.zeros_like(seg)
    south = np.zeros_like(seg)
    southeast = np.zeros_like(seg)
    east[:, :-1] = seg[:, 1:]
    south[:-1, :] = seg[1:, :]
    southeast[:-1, :-1] = seg[1:, 1:]
    boundary = (seg ^ east) | (seg ^ south) | (seg ^ southeast)
    boundary[-1, :] = seg[-1, :] ^ east[-1, :]
    boundary[:, -1] = seg[:, -1] ^ south[:, -1]
    boundary[-1, -1] = False
    if w == width and h == height:
        return boundary
    bmap = np.zeros((height, width), dtype=bool)
    for x in range(w):
        for y in range(h):
            if boundary[y, x]:
                j = 1 + math.floor((y - 1) + height / h)
                i = 1 + math.floor((x - 1) + width / h)
                bmap[j, i] = True
    return bmap


def _boundary_f_measure(
    foreground_mask: np.ndarray,
    gt_mask: np.ndarray,
    void_pixels: np.ndarray | None = None,
    bound_th: float = 0.008,
) -> float:
    if np.atleast_3d(foreground_mask).shape[2] != 1:
        raise ValueError("Expected a 2D foreground mask or single-channel mask")
    if void_pixels is None:
        void_pixels = np.zeros_like(foreground_mask, dtype=bool)
    else:
        void_pixels = void_pixels.astype(bool)
    bound_pix = bound_th if bound_th >= 1 else np.ceil(bound_th * np.linalg.norm(foreground_mask.shape))
    fg_boundary = _seg2bmap(foreground_mask * np.logical_not(void_pixels))
    gt_boundary = _seg2bmap(gt_mask * np.logical_not(void_pixels))
    fg_dil = _dilate(fg_boundary, bound_pix)
    gt_dil = _dilate(gt_boundary, bound_pix)
    gt_match = gt_boundary * fg_dil
    fg_match = fg_boundary * gt_dil
    n_fg = np.sum(fg_boundary)
    n_gt = np.sum(gt_boundary)
    if n_fg == 0 and n_gt > 0:
        precision = 1
        recall = 0
    elif n_fg > 0 and n_gt == 0:
        precision = 0
        recall = 1
    elif n_fg == 0 and n_gt == 0:
        precision = 1
        recall = 1
    else:
        precision = np.sum(fg_match) / float(n_fg)
        recall = np.sum(gt_match) / float(n_gt)
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def compute_sample_metrics(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    if gt.shape != pred.shape:
        raise ValueError(f"GT shape {gt.shape} and pred shape {pred.shape} mismatch")
    j = float(np.mean(db_eval_iou(gt, pred)))
    f = float(np.mean(db_eval_boundary(gt, pred)))
    return {"J": j, "F": f, "J&F": (j + f) / 2}


def summarize_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float | int]:
    if not metrics:
        return {"count": 0}
    return {
        "count": len(metrics),
        "J": mean(item.get("J", 0.0) for item in metrics.values()),
        "F": mean(item.get("F", 0.0) for item in metrics.values()),
        "J&F": mean(item.get("J&F", 0.0) for item in metrics.values()),
    }


def paired_delta(
    baseline: dict[str, dict[str, float]],
    candidate: dict[str, dict[str, float]],
    metric: str = "J&F",
) -> dict[str, float | int]:
    keys = sorted(set(baseline) & set(candidate))
    if not keys:
        return {"count": 0, "delta": 0.0}
    return {"count": len(keys), "delta": mean(candidate[k].get(metric, 0.0) - baseline[k].get(metric, 0.0) for k in keys)}


__all__ = [
    "build_ground_truth",
    "compute_sample_metrics",
    "db_eval_boundary",
    "db_eval_iou",
    "decode_rle",
    "load_gt_resources",
    "paired_delta",
    "resize_volume_nearest",
    "summarize_metrics",
]
