from __future__ import annotations

import json
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from coast.datasets import SampleEntry
from coast.evaluation import _accelerated as accelerated
from coast.evaluation import build_ground_truth, compute_sample_metrics, db_eval_boundary, db_eval_iou, load_gt_resources, resize_volume_nearest


def _full_mask_rle(height: int, width: int) -> dict[str, object]:
    return {"size": [height, width], "counts": [0, height * width]}


def test_mevis_mask_dict_builds_ground_truth_volume(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    meta_dir.mkdir(parents=True)
    (meta_dir / "mask_dict.json").write_text(json.dumps({"7": [_full_mask_rle(3, 4), _full_mask_rle(3, 4)]}))
    sample = SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id="0",
        sentence="object",
        frame_dir=Path("/frames"),
        frame_names=["00000", "00001"],
        anno_ids=[7],
    )

    resources = load_gt_resources(["mevis"], data_root, "valid_u")
    gt = build_ground_truth(sample, resources["mevis"])

    assert gt is not None
    assert gt.shape == (2, 3, 4)
    assert gt.dtype == np.uint8
    assert int(gt.sum()) == 24


def test_compute_sample_metrics_returns_perfect_match_and_resizes_predictions() -> None:
    gt = np.ones((2, 4, 4), dtype=np.uint8)
    pred = np.ones((2, 2, 2), dtype=np.uint8)
    resized = resize_volume_nearest(pred, height=4, width=4)

    metrics = compute_sample_metrics(gt, resized)

    assert metrics == {"J": 1.0, "F": 1.0, "J&F": 1.0}


def test_compute_sample_metrics_matches_revos_reference_fixture() -> None:
    gt = np.zeros((2, 12, 14), dtype=np.uint8)
    pred = np.zeros_like(gt)
    gt[0, 2:8, 3:10] = 1
    pred[0, 3:9, 4:11] = 1
    gt[1, 1:6, 1:6] = 1
    pred[1, 1:6, 1:6] = 1

    expected_j = float(np.mean(db_eval_iou(gt, pred)))
    expected_f = float(np.mean(db_eval_boundary(gt, pred)))
    metrics = compute_sample_metrics(gt, pred)

    assert metrics["J"] == expected_j
    assert metrics["F"] == expected_f
    assert metrics["J&F"] == (expected_j + expected_f) / 2


def test_compute_sample_metrics_matches_us_tsg_revos_reference(monkeypatch) -> None:
    def disk(radius: float) -> np.ndarray:
        radius_int = int(np.ceil(float(radius)))
        axis = np.arange(-radius_int, radius_int + 1)
        yy, xx = np.meshgrid(axis, axis, indexing="ij")
        return ((xx * xx + yy * yy) <= radius_int * radius_int).astype(np.uint8)

    def dilate(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        radius_y = kernel.shape[0] // 2
        radius_x = kernel.shape[1] // 2
        padded = np.pad(mask.astype(np.uint8), ((radius_y, radius_y), (radius_x, radius_x)))
        out = np.zeros_like(mask, dtype=np.uint8)
        active = np.argwhere(kernel > 0)
        for dy, dx in active:
            out |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
        return out

    cv2_module = types.ModuleType("cv2")
    cv2_module.dilate = dilate
    monkeypatch.setitem(sys.modules, "cv2", cv2_module)

    skimage_module = types.ModuleType("skimage")
    morphology_module = types.ModuleType("skimage.morphology")
    morphology_module.disk = disk
    skimage_module.morphology = morphology_module
    monkeypatch.setitem(sys.modules, "skimage", skimage_module)
    monkeypatch.setitem(sys.modules, "skimage.morphology", morphology_module)
    ref_path = Path("/mnt/csip-500/share/fuyijun/US-TSG/src/third_parts/revos/utils/metircs.py")
    spec = importlib.util.spec_from_file_location("us_tsg_revos_metrics", ref_path)
    assert spec is not None and spec.loader is not None
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    gt = np.zeros((2, 12, 14), dtype=np.uint8)
    pred = np.zeros_like(gt)
    gt[0, 2:8, 3:10] = 1
    pred[0, 3:9, 4:11] = 1
    gt[1, 1:6, 1:6] = 1
    pred[1, 1:6, 1:6] = 1

    expected_j = float(np.mean(reference.db_eval_iou(gt, pred)))
    expected_f = float(np.mean(reference.db_eval_boundary(gt, pred)))
    metrics = compute_sample_metrics(gt, pred)

    assert metrics["J"] == expected_j
    assert metrics["F"] == expected_f
    assert metrics["J&F"] == (expected_j + expected_f) / 2


@pytest.mark.parametrize("use_numba", [False, True])
def test_accelerated_metric_branches_match_on_volume_with_voids(monkeypatch, use_numba: bool) -> None:
    gt = np.zeros((3, 6, 7), dtype=np.uint8)
    pred = np.zeros_like(gt)
    void = np.zeros_like(gt)
    gt[0, 1:4, 2:5] = 1
    pred[0, 2:5, 3:6] = 1
    gt[1, 0:3, 0:3] = 1
    pred[1, 0:3, 0:3] = 1
    gt[2, 2:6, 1:4] = 1
    pred[2, 1:5, 1:4] = 1
    void[2, 0, 0] = 1
    void[2, 5, 6] = 1

    monkeypatch.setattr(accelerated, "NUMBA_AVAILABLE", use_numba)
    iou = accelerated.db_eval_iou(gt, pred, void)
    boundary = accelerated.db_eval_boundary(gt, pred, void)

    monkeypatch.setattr(accelerated, "NUMBA_AVAILABLE", not use_numba)
    assert np.allclose(accelerated.db_eval_iou(gt, pred, void), iou)
    assert np.allclose(accelerated.db_eval_boundary(gt, pred, void), boundary)


@pytest.mark.parametrize("use_numba", [False, True])
def test_accelerated_metric_branches_match_on_empty_single_frame(monkeypatch, use_numba: bool) -> None:
    gt = np.zeros((8, 8), dtype=np.uint8)
    pred = np.zeros_like(gt)
    void = np.zeros_like(gt)
    void[0, 0] = 1
    void[7, 7] = 1

    monkeypatch.setattr(accelerated, "NUMBA_AVAILABLE", use_numba)
    iou = accelerated.db_eval_iou(gt, pred, void)
    boundary = accelerated.db_eval_boundary(gt, pred, void)

    monkeypatch.setattr(accelerated, "NUMBA_AVAILABLE", not use_numba)
    assert accelerated.db_eval_iou(gt, pred, void) == iou
    assert accelerated.db_eval_boundary(gt, pred, void) == boundary
