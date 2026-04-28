from __future__ import annotations

import json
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


def _iou_per_frame(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    gt_bool = gt.astype(bool)
    pred_bool = pred.astype(bool)
    intersection = np.logical_and(gt_bool, pred_bool).sum(axis=(-2, -1))
    union = np.logical_or(gt_bool, pred_bool).sum(axis=(-2, -1))
    scores = np.ones_like(union, dtype=float)
    valid = union > 0
    scores[valid] = intersection[valid] / union[valid]
    return scores


def _boundary(mask: np.ndarray) -> np.ndarray:
    mask_bool = mask.astype(bool)
    boundary = np.zeros_like(mask_bool)
    boundary[:-1, :] |= mask_bool[:-1, :] != mask_bool[1:, :]
    boundary[:, :-1] |= mask_bool[:, :-1] != mask_bool[:, 1:]
    return boundary


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    try:
        import cv2

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    except Exception:  # pragma: no cover - fallback for minimal envs
        padded = np.pad(mask.astype(bool), radius)
        out = np.zeros_like(mask, dtype=bool)
        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                out |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
        return out


def _boundary_f(gt: np.ndarray, pred: np.ndarray) -> float:
    if np.array_equal(gt, pred):
        return 1.0
    gt_boundary = _boundary(gt)
    pred_boundary = _boundary(pred)
    if not gt_boundary.any() and not pred_boundary.any():
        return 1.0
    if not gt_boundary.any() or not pred_boundary.any():
        return 0.0
    radius = max(1, int(np.ceil(0.008 * np.linalg.norm(gt.shape))))
    pred_match = np.logical_and(pred_boundary, _dilate(gt_boundary, radius)).sum()
    gt_match = np.logical_and(gt_boundary, _dilate(pred_boundary, radius)).sum()
    precision = pred_match / max(1, pred_boundary.sum())
    recall = gt_match / max(1, gt_boundary.sum())
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def compute_sample_metrics(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    if gt.shape != pred.shape:
        raise ValueError(f"GT shape {gt.shape} and pred shape {pred.shape} mismatch")
    j = float(_iou_per_frame(gt, pred).mean())
    f = float(np.array([_boundary_f(gt[idx], pred[idx]) for idx in range(gt.shape[0])]).mean())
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
    "decode_rle",
    "load_gt_resources",
    "paired_delta",
    "resize_volume_nearest",
    "summarize_metrics",
]
