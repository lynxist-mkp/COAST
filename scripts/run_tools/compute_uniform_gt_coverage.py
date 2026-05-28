#!/usr/bin/env python3
"""Compute mean GT coverage for MeViS V2 valid_u under uniform 5-frame sampling."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from coast.datasets import collect_samples, filter_samples
from coast.methods.mosaic import evenly_spaced_indices


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute mean GT coverage for MeViS V2 valid_u with uniform 5-frame sampling."
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("COAST_DATA_ROOT"),
        help="Path to the COAST data root (defaults to COAST_DATA_ROOT).",
    )
    parser.add_argument(
        "--keys-file",
        default="keys/mevis_v2.txt",
        help=(
            "Optional sample key filter relative to the repo root. "
            "Set to an empty string to use the full valid_u metadata."
        ),
    )
    parser.add_argument(
        "--split",
        default="valid_u",
        help="Dataset split to evaluate (default: valid_u).",
    )
    parser.add_argument(
        "--clip-frame-count",
        type=int,
        default=5,
        help="Number of uniformly sampled frames per sample (default: 5).",
    )
    return parser.parse_args()


def _load_mask_dict(mask_dir: Path) -> dict[str | int, list[object]]:
    pkl_path = mask_dir / "mask_dict.pkl"
    json_path = mask_dir / "mask_dict.json"
    if pkl_path.exists():
        return pickle.loads(pkl_path.read_bytes())
    if json_path.exists():
        return json.loads(json_path.read_text())
    raise FileNotFoundError(f"No mask_dict found in {mask_dir}")


def _is_positive_rle(rle: object) -> bool:
    if not isinstance(rle, dict):
        return False
    counts = rle.get("counts")
    if isinstance(counts, str):
        return bool(counts)
    if isinstance(counts, list):
        return any(isinstance(value, (int, float)) and value > 0 for value in counts)
    return False


def _gt_positive_frames(mask_dict: dict[str | int, list[object]], anno_ids: list[int | str] | None) -> set[int]:
    positive_frames: set[int] = set()
    if not anno_ids:
        return positive_frames
    for anno_id in anno_ids:
        seq = mask_dict.get(anno_id) or mask_dict.get(str(anno_id))
        if seq is None:
            try:
                seq = mask_dict.get(int(anno_id))
            except (TypeError, ValueError):
                seq = None
        if seq is None:
            continue
        for frame_idx, rle in enumerate(seq):
            if _is_positive_rle(rle):
                positive_frames.add(frame_idx)
    return positive_frames


def main() -> int:
    args = _parse_args()
    if not args.data_root:
        raise SystemExit("Missing --data-root and COAST_DATA_ROOT is not set.")
    if args.clip_frame_count < 1:
        raise SystemExit("--clip-frame-count must be >= 1")

    data_root = Path(args.data_root).expanduser()
    samples = collect_samples("mevis", data_root, args.split, project_root=REPO_ROOT)
    if args.keys_file:
        samples = filter_samples(samples, keys_file=args.keys_file, project_root=REPO_ROOT)

    mask_dir = data_root / "video_datas" / "mevis" / args.split
    mask_dict = _load_mask_dict(mask_dir)

    coverages: list[float] = []
    skipped_missing_anno = 0
    skipped_no_gt = 0
    skipped_empty_frames = 0

    for sample in samples:
        if not sample.frame_names:
            skipped_empty_frames += 1
            continue
        if not sample.anno_ids:
            skipped_missing_anno += 1
            continue

        gt_positive = _gt_positive_frames(mask_dict, sample.anno_ids)
        if not gt_positive:
            skipped_no_gt += 1
            continue

        sampled_frames = set(
            evenly_spaced_indices(0, len(sample.frame_names) - 1, args.clip_frame_count)
        )
        if not sampled_frames:
            skipped_empty_frames += 1
            continue

        coverages.append(len(gt_positive & sampled_frames) / len(gt_positive))

    mean_coverage = (sum(coverages) / len(coverages) * 100.0) if coverages else 0.0
    key_suffix = f" (keys={args.keys_file})" if args.keys_file else ""
    print(
        f"mevis/{args.split}{key_suffix}: "
        f"mean_gt_coverage={mean_coverage:.2f}% "
        f"evaluated={len(coverages)} "
        f"skipped={len(samples) - len(coverages)} "
        f"(no_gt={skipped_no_gt}, empty_frames={skipped_empty_frames}, missing_anno={skipped_missing_anno})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
