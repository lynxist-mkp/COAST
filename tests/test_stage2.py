from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from coast.datasets import SampleEntry, filter_samples
from coast.segmentation import StageTwoResult, normalize_masks_array


def test_stage2_result_json_round_trip(tmp_path: Path) -> None:
    result = StageTwoResult(
        sample_key="mevis/vid1/0",
        backend="sa2va",
        backend_runtime_mode="cuda_extension",
        stage1_artifact="artifacts/stage1/mevis__vid1__0.json",
        clip_indices=[1, 3, 5],
        clip_mask_path="artifacts/stage2/mevis__vid1__0/clip_masks.npy",
        full_mask_path="artifacts/stage2/mevis__vid1__0/full_masks.npy",
        prediction_text="segmented object",
        warnings=["sam2 warning"],
    )
    path = tmp_path / "result.json"
    result.write_json(path)

    restored = StageTwoResult.from_dict(json.loads(path.read_text()))

    assert restored == result


def test_normalize_masks_array_accepts_common_mask_shapes() -> None:
    assert normalize_masks_array([[0, 1], [1, 0]]).shape == (1, 2, 2)
    assert normalize_masks_array(np.ones((2, 1, 3, 4), dtype=np.float32)).shape == (2, 3, 4)
    assert normalize_masks_array(np.ones((2, 3, 4), dtype=bool)).dtype == np.uint8
    assert normalize_masks_array(np.ones((1, 2, 3, 4, 5))) is None


def test_filter_samples_honors_keys_file_and_max_samples(tmp_path: Path) -> None:
    samples = [
        SampleEntry("mevis", "vid1", "0", "a", Path("/frames"), [], None),
        SampleEntry("mevis", "vid1", "1", "b", Path("/frames"), [], None),
        SampleEntry("mevis", "vid2", "0", "c", Path("/frames"), [], None),
    ]
    keys_file = tmp_path / "keys.txt"
    keys_file.write_text("mevis/vid1/1\nmevis/vid2/0\n")

    filtered = filter_samples(samples, keys_file=str(keys_file), project_root=tmp_path, max_samples=1)

    assert [sample.exp_id for sample in filtered] == ["1"]
