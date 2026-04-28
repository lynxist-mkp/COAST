from __future__ import annotations

import json
from pathlib import Path

from coast.datasets import check_dataset_assets, collect_samples, sample_key


def test_mevis_loader_normalizes_samples_to_shared_schema(tmp_path: Path) -> None:
    root = tmp_path / "data"
    meta_dir = root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    (frame_dir / "00000.jpg").write_bytes(b"fake")
    (frame_dir / "00001.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": ["00000", "00001"],
                        "expressions": {
                            "0": {
                                "exp": "the red object",
                                "anno_id": [7],
                            }
                        },
                    }
                }
            }
        )
    )

    samples = collect_samples("mevis", root, "valid_u")

    assert len(samples) == 1
    assert samples[0].dataset == "mevis"
    assert samples[0].video == "vid1"
    assert samples[0].exp_id == "0"
    assert samples[0].sentence == "the red object"
    assert samples[0].frame_names == ["00000", "00001"]
    assert samples[0].anno_ids == [7]
    assert sample_key(samples[0]) == "mevis/vid1/0"


def test_davis_val_alias_resolves_to_valid(tmp_path: Path) -> None:
    root = tmp_path / "data"
    meta_dir = root / "video_datas" / "davis17" / "meta_expressions" / "valid"
    frame_dir = root / "video_datas" / "davis17" / "valid" / "JPEGImages" / "480p" / "dog"
    frame_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    (frame_dir / "00000.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "dog": {
                        "frames": ["00000"],
                        "expressions": {"1": {"expression": "dog running", "anno_id": [1]}},
                    }
                }
            }
        )
    )

    samples = collect_samples("davis17", root, "val")

    assert len(samples) == 1
    assert sample_key(samples[0]) == "davis17/dog/1"


def test_collect_samples_accepts_video_datas_root(tmp_path: Path) -> None:
    video_datas = tmp_path / "data" / "video_datas"
    meta_dir = video_datas / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    (frame_dir / "00000.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": ["00000"],
                        "expressions": {"0": {"exp": "object"}},
                    }
                }
            }
        )
    )

    samples = collect_samples("mevis", video_datas, "valid_u")

    assert sample_key(samples[0]) == "mevis/vid1/0"


def test_dataset_asset_check_reports_missing_active_mevis_valid_u_meta(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "video_datas" / "mevis" / "valid_u").mkdir(parents=True)

    report = check_dataset_assets("mevis", root, "valid_u")

    assert report.dataset == "mevis"
    assert report.split == "valid_u"
    assert report.expressions_ok is False
    assert "meta_expressions.json" in ";".join(report.expression_candidates)
