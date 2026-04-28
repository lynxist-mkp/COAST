from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from coast.segmentation import normalize_masks_array


def resize_mask(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    height, width = target_size
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask.astype(np.uint8)
    return np.array(Image.fromarray(mask.astype(np.uint8)).resize((width, height), Image.NEAREST))


def dump_frames_to_tempdir(frames: Sequence[Any], target_size: int | None = None) -> str:
    temp_dir = tempfile.mkdtemp(prefix="coast_sam2_frames_")
    for idx, frame in enumerate(frames):
        image = frame
        if target_size:
            image = image.resize((target_size, target_size))
        image.save(Path(temp_dir) / f"{idx:05d}.jpg")
    return temp_dir


def propagate_with_sam2(
    *,
    frames: Sequence[Any],
    clip_indices: Sequence[int],
    clip_masks: np.ndarray | None,
    sam2_config: str | None,
    sam2_checkpoint: str | None,
    device: str = "cuda",
    apply_postprocessing: bool = True,
) -> np.ndarray | None:
    if not sam2_config or not sam2_checkpoint:
        return None
    mask_array = normalize_masks_array(clip_masks)
    if mask_array is None or not clip_indices or not frames:
        return None
    try:
        from third_parts.sam2.build_sam import build_sam2_video_predictor
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError(f"SAM2 vendor import failed: {exc}") from exc

    temp_dir: str | None = None
    try:
        predictor = build_sam2_video_predictor(
            config_file=str(sam2_config),
            ckpt_path=str(sam2_checkpoint),
            device=str(device),
            apply_postprocessing=apply_postprocessing,
        )
        target_img_size = getattr(predictor, "image_size", None)
        temp_dir = dump_frames_to_tempdir(frames, target_size=target_img_size)
        state = predictor.init_state(temp_dir)
        frame_width, frame_height = frames[0].size
        cond_frames: list[int] = []
        for local_idx, frame_idx in enumerate(clip_indices):
            if local_idx >= len(mask_array) or frame_idx >= len(frames):
                continue
            if target_img_size:
                mask = resize_mask(mask_array[local_idx], (target_img_size, target_img_size))
            else:
                mask = resize_mask(mask_array[local_idx], (frame_height, frame_width))
            predictor.add_new_mask(state, int(frame_idx), obj_id=1, mask=(mask > 0))
            cond_frames.append(int(frame_idx))
        if not cond_frames:
            return None
        tracked = np.zeros((len(frames), frame_height, frame_width), dtype=np.uint8)

        def ingest(iterator: Any) -> None:
            for frame_idx, obj_ids, video_res_masks in iterator:
                if not obj_ids or video_res_masks is None:
                    continue
                mask_tensor = video_res_masks[0]
                if getattr(mask_tensor, "ndim", None) == 4:
                    mask_tensor = mask_tensor[0, 0]
                elif getattr(mask_tensor, "ndim", None) == 3:
                    mask_tensor = mask_tensor[0]
                mask_np = (mask_tensor > 0).to("cpu").numpy().astype(np.uint8)
                if mask_np.shape != (frame_height, frame_width):
                    mask_np = resize_mask(mask_np, (frame_height, frame_width))
                tracked[int(frame_idx)] = mask_np

        start_forward = min(cond_frames)
        ingest(predictor.propagate_in_video(state, start_frame_idx=start_forward, reverse=False))
        if start_forward > 0:
            ingest(predictor.propagate_in_video(state, start_frame_idx=max(cond_frames), reverse=True))
        return tracked
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


__all__ = ["dump_frames_to_tempdir", "propagate_with_sam2", "resize_mask"]
