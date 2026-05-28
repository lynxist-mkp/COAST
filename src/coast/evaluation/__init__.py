from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np

from coast.datasets import SampleEntry
from coast.evaluation._accelerated import NUMBA_AVAILABLE, db_eval_boundary, db_eval_iou


def resolve_mask_path(dataset_root: Path, dataset: str, split: str) -> Path | None:
    for candidate in (
        dataset_root / "video_datas" / dataset / split / "mask_dict.pkl",
        dataset_root / "video_datas" / dataset / split / "mask_dict.json",
    ):
        if candidate.is_file():
            return candidate
    png_dir = dataset_root / "video_datas" / dataset / split / "Annotations"
    if png_dir.is_dir():
        return png_dir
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
        if mask_path is None:
            continue
        if mask_path.is_dir():
            resources[dataset] = {"annotations": mask_path}
        else:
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


def _build_gt_from_png(sample: SampleEntry, ann_root: Path) -> np.ndarray | None:
    from PIL import Image

    frame_to_idx = {name: i for i, name in enumerate(sample.frame_names)}
    height: int | None = None
    width: int | None = None

    # Collect per-anno_id masks indexed by frame index
    anno_masks: list[dict[int, np.ndarray]] = []
    for anno_id in sample.anno_ids:
        mask_dir = ann_root / sample.video / str(anno_id)
        if not mask_dir.is_dir():
            return None
        masks: dict[int, np.ndarray] = {}
        for png_path in sorted(mask_dir.glob("*.png")):
            frame_name = png_path.stem
            frame_idx = frame_to_idx.get(frame_name)
            if frame_idx is None:
                continue
            img = Image.open(png_path)
            arr = np.array(img)
            if arr.ndim == 2:
                arr_bin = (arr > 128).astype(np.uint8)
            elif arr.ndim == 3:
                arr_bin = (arr[:, :, 0] > 128).astype(np.uint8)
            else:
                continue
            masks[frame_idx] = arr_bin
            if height is None:
                height, width = arr_bin.shape
        if masks:
            anno_masks.append(masks)

    if height is None or width is None or not anno_masks:
        return None

    gt = np.zeros((len(sample.frame_names), height, width), dtype=np.uint8)
    for frame_idx in range(len(sample.frame_names)):
        for masks in anno_masks:
            mask = masks.get(frame_idx)
            if mask is not None:
                gt[frame_idx] |= mask
    return gt


def build_ground_truth(sample: SampleEntry, gt_resource: dict[str, Any] | None) -> np.ndarray | None:
    if not gt_resource or not sample.anno_ids:
        return None

    # PNG annotation path
    ann_root = gt_resource.get("annotations")
    if isinstance(ann_root, Path) and ann_root.is_dir():
        return _build_gt_from_png(sample, ann_root)

    # RLE mask_dict path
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
    from PIL import Image

    resized = []
    for mask in volume:
        resized.append(np.array(Image.fromarray(mask.astype(np.uint8)).resize((width, height), Image.NEAREST)))
    return np.stack(resized, axis=0).astype(np.uint8)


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
