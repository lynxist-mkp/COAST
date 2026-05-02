from __future__ import annotations

import math
from typing import Any

import numpy as np

try:  # pragma: no cover - import availability is environment-dependent
    from numba import njit
except Exception:  # pragma: no cover - fallback when numba is unavailable
    NUMBA_AVAILABLE = False

    def njit(*args: Any, **kwargs: Any):
        if args and callable(args[0]) and not kwargs:
            return args[0]

        def decorator(func):
            return func

        return decorator
else:  # pragma: no cover - exercised indirectly when numba is installed
    NUMBA_AVAILABLE = True


def _to_bool_array(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=np.bool_)


def _validate_masks(annotation: np.ndarray, segmentation: np.ndarray) -> None:
    if annotation.shape != segmentation.shape:
        raise ValueError(f"Annotation({annotation.shape}) and segmentation:{segmentation.shape} dimensions do not match.")


def _validate_void_pixels(annotation: np.ndarray, void_pixels: np.ndarray) -> None:
    if annotation.shape != void_pixels.shape:
        raise ValueError(f"Annotation({annotation.shape}) and void pixels:{void_pixels.shape} dimensions do not match.")


def _db_eval_iou_python(annotation: np.ndarray, segmentation: np.ndarray, void_pixels: np.ndarray) -> np.ndarray | float:
    intersection = np.sum((segmentation & annotation) & np.logical_not(void_pixels), axis=(-2, -1))
    union = np.sum((segmentation | annotation) & np.logical_not(void_pixels), axis=(-2, -1))
    jaccard = np.ones_like(union, dtype=float)
    valid = union > 0
    if np.any(valid):
        jaccard[valid] = intersection[valid] / union[valid]
    if jaccard.ndim == 0:
        return float(jaccard)
    return jaccard


@njit(cache=True)
def _db_eval_iou_frame(annotation: np.ndarray, segmentation: np.ndarray, void_pixels: np.ndarray) -> float:
    h, w = annotation.shape
    intersection = 0
    union = 0
    for y in range(h):
        for x in range(w):
            if void_pixels[y, x]:
                continue
            ann = annotation[y, x]
            seg = segmentation[y, x]
            if ann and seg:
                intersection += 1
                union += 1
            elif ann or seg:
                union += 1
    if union == 0:
        return 1.0
    return float(intersection / union)


@njit(cache=True)
def _db_eval_iou_volume(annotation: np.ndarray, segmentation: np.ndarray, void_pixels: np.ndarray) -> np.ndarray:
    frames = annotation.shape[0]
    out = np.empty(frames, dtype=np.float64)
    for frame_id in range(frames):
        out[frame_id] = _db_eval_iou_frame(annotation[frame_id], segmentation[frame_id], void_pixels[frame_id])
    return out


def db_eval_iou(annotation: np.ndarray, segmentation: np.ndarray, void_pixels: np.ndarray | None = None) -> np.ndarray | float:
    _validate_masks(annotation, segmentation)
    annotation_bool = _to_bool_array(annotation)
    segmentation_bool = _to_bool_array(segmentation)
    if void_pixels is None:
        void_bool = np.zeros_like(segmentation_bool, dtype=np.bool_)
    else:
        _validate_void_pixels(annotation_bool, void_pixels)
        void_bool = _to_bool_array(void_pixels)

    if NUMBA_AVAILABLE and annotation_bool.ndim in (2, 3):
        if annotation_bool.ndim == 2:
            return float(_db_eval_iou_frame(annotation_bool, segmentation_bool, void_bool))
        return _db_eval_iou_volume(annotation_bool, segmentation_bool, void_bool)
    return _db_eval_iou_python(annotation_bool, segmentation_bool, void_bool)


def _disk(radius: float) -> np.ndarray:
    radius_int = int(math.ceil(float(radius)))
    axis = np.arange(-radius_int, radius_int + 1)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return ((xx * xx + yy * yy) <= radius_int * radius_int).astype(np.uint8)


def _dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    kernel = _disk(radius)
    try:  # pragma: no cover - cv2 may be absent in lightweight envs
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


@njit(cache=True)
def _disk_offsets(radius: int) -> np.ndarray:
    size = (2 * radius + 1) * (2 * radius + 1)
    offsets = np.empty((size, 2), dtype=np.int64)
    count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx <= radius * radius:
                offsets[count, 0] = dy
                offsets[count, 1] = dx
                count += 1
    return offsets[:count]


@njit(cache=True)
def _seg2bmap_same_shape(seg: np.ndarray) -> np.ndarray:
    h, w = seg.shape
    boundary = np.zeros((h, w), dtype=np.bool_)
    for y in range(h):
        for x in range(w):
            val = seg[y, x]
            if y == h - 1 and x == w - 1:
                boundary[y, x] = False
                continue
            if y == h - 1:
                boundary[y, x] = val ^ seg[y, x + 1]
                continue
            if x == w - 1:
                boundary[y, x] = val ^ seg[y + 1, x]
                continue
            east = seg[y, x + 1]
            south = seg[y + 1, x]
            southeast = seg[y + 1, x + 1]
            boundary[y, x] = (val ^ east) or (val ^ south) or (val ^ southeast)
    boundary[h - 1, w - 1] = False
    return boundary


@njit(cache=True)
def _binary_dilate(mask: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((h, w), dtype=np.bool_)
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            for offset_id in range(offsets.shape[0]):
                yy = y + offsets[offset_id, 0]
                xx = x + offsets[offset_id, 1]
                if 0 <= yy < h and 0 <= xx < w:
                    out[yy, xx] = True
    return out


@njit(cache=True)
def _boundary_f_measure_frame(foreground_mask: np.ndarray, gt_mask: np.ndarray, bound_pix: int) -> float:
    fg_boundary = _seg2bmap_same_shape(foreground_mask)
    gt_boundary = _seg2bmap_same_shape(gt_mask)
    offsets = _disk_offsets(bound_pix)
    fg_dil = _binary_dilate(fg_boundary, offsets)
    gt_dil = _binary_dilate(gt_boundary, offsets)
    n_fg = 0
    n_gt = 0
    fg_match = 0
    gt_match = 0
    h, w = fg_boundary.shape
    for y in range(h):
        for x in range(w):
            if fg_boundary[y, x]:
                n_fg += 1
                if gt_dil[y, x]:
                    fg_match += 1
            if gt_boundary[y, x]:
                n_gt += 1
                if fg_dil[y, x]:
                    gt_match += 1
    if n_fg == 0 and n_gt > 0:
        precision = 1.0
        recall = 0.0
    elif n_fg > 0 and n_gt == 0:
        precision = 0.0
        recall = 1.0
    elif n_fg == 0 and n_gt == 0:
        precision = 1.0
        recall = 1.0
    else:
        precision = fg_match / float(n_fg)
        recall = gt_match / float(n_gt)
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


@njit(cache=True)
def _boundary_f_measure_volume(foreground_mask: np.ndarray, gt_mask: np.ndarray, bound_pix: int) -> np.ndarray:
    frames = foreground_mask.shape[0]
    out = np.empty(frames, dtype=np.float64)
    for frame_id in range(frames):
        out[frame_id] = _boundary_f_measure_frame(foreground_mask[frame_id], gt_mask[frame_id], bound_pix)
    return out


def _boundary_f_measure_python(
    foreground_mask: np.ndarray,
    gt_mask: np.ndarray,
    void_pixels: np.ndarray | None = None,
    bound_th: float = 0.008,
) -> float:
    return _boundary_f_measure(foreground_mask, gt_mask, void_pixels, bound_th)


def db_eval_boundary(
    annotation: np.ndarray,
    segmentation: np.ndarray,
    void_pixels: np.ndarray | None = None,
    bound_th: float = 0.008,
) -> np.ndarray | float:
    _validate_masks(annotation, segmentation)
    if void_pixels is not None and annotation.shape != void_pixels.shape:
        raise ValueError(f"Annotation({annotation.shape}) and void pixels:{void_pixels.shape} dimensions do not match.")

    annotation_bool = _to_bool_array(annotation)
    segmentation_bool = _to_bool_array(segmentation)
    if void_pixels is None:
        void_bool = np.zeros_like(segmentation_bool, dtype=np.bool_)
    else:
        void_bool = _to_bool_array(void_pixels)

    if NUMBA_AVAILABLE and annotation_bool.ndim in (2, 3):
        bound_pix = int(np.ceil(bound_th if bound_th >= 1 else bound_th * np.linalg.norm(segmentation_bool.shape[-2:])))
        if annotation_bool.ndim == 2:
            foreground_mask = segmentation_bool & np.logical_not(void_bool)
            gt_mask = annotation_bool & np.logical_not(void_bool)
            return float(_boundary_f_measure_frame(foreground_mask, gt_mask, bound_pix))
        foreground_mask = segmentation_bool & np.logical_not(void_bool)
        gt_mask = annotation_bool & np.logical_not(void_bool)
        return _boundary_f_measure_volume(foreground_mask, gt_mask, bound_pix)

    if annotation_bool.ndim == 3:
        results = np.zeros(annotation_bool.shape[0], dtype=float)
        for frame_id in range(annotation_bool.shape[0]):
            void_frame = None if void_bool is None else void_bool[frame_id]
            results[frame_id] = _boundary_f_measure_python(
                segmentation_bool[frame_id],
                annotation_bool[frame_id],
                void_frame,
                bound_th,
            )
        return results
    if annotation_bool.ndim == 2:
        return _boundary_f_measure_python(segmentation_bool, annotation_bool, void_bool, bound_th)
    raise ValueError(f"db_eval_boundary does not support tensors with {annotation_bool.ndim} dimensions")


__all__ = [
    "NUMBA_AVAILABLE",
    "db_eval_boundary",
    "db_eval_iou",
]
