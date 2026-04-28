from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from coast.datasets import SampleEntry
from coast.evaluation import build_ground_truth, compute_sample_metrics, load_gt_resources, resize_volume_nearest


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
