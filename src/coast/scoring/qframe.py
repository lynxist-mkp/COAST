from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coast.config import MethodConfig
from coast.datasets import SampleEntry
from coast.methods.mosaic import build_mosaic_groups

DEFAULT_LONGCLIP_ROOT = Path("/mnt/csip-500/share/fuyijun/Long-CLIP")

_LONGCLIP_MODULE: Any | None = None
_LONGCLIP_MODEL: Any | None = None
_LONGCLIP_PROCESSOR: Any | None = None
_LONGCLIP_DEVICE: Any | None = None
_LONGCLIP_ROOT_IN_USE: Path | None = None
_LONGCLIP_CHECKPOINT_IN_USE: Path | None = None


def resolve_longclip_root(override: str | Path | None) -> Path:
    candidates = [
        override,
        os.environ.get("COAST_LONGCLIP_ROOT"),
        os.environ.get("LONGCLIP_ROOT"),
        DEFAULT_LONGCLIP_ROOT,
    ]
    for candidate in candidates:
        if candidate:
            return Path(candidate).expanduser()
    return DEFAULT_LONGCLIP_ROOT


def resolve_longclip_checkpoint(model_registry_path: str | Path | None, override: str | Path | None = None) -> Path:
    candidates = [
        override,
        os.environ.get("COAST_LONGCLIP_CHECKPOINT"),
        os.environ.get("LONGCLIP_CHECKPOINT"),
        model_registry_path,
    ]
    selected = next((Path(candidate).expanduser() for candidate in candidates if candidate), None)
    if selected is None:
        return Path("longclip-L.pt")
    if selected.suffix == ".pt":
        return selected
    return selected / "longclip-L.pt"


def validate_longclip_repo(root: Path) -> None:
    if not root.exists():
        raise RuntimeError(f"Long-CLIP repo is missing: {root}")
    if not (root / "model" / "longclip.py").is_file():
        raise RuntimeError(f"Long-CLIP repo is missing model/longclip.py: {root}")


def validate_longclip_checkpoint(checkpoint: Path) -> None:
    if not checkpoint.is_file():
        raise RuntimeError(f"Long-CLIP checkpoint is missing: {checkpoint}")


def ensure_runtime_available() -> None:
    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError(
            "qframe scoring requires torch. Install COAST with a torch extra, for example "
            "`UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh`."
        ) from exc
    try:
        from PIL import Image  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError("qframe scoring requires pillow/PIL to load video frames.") from exc


def ensure_longclip_module(root: Path) -> Any:
    global _LONGCLIP_MODULE
    validate_longclip_repo(root)
    if _LONGCLIP_MODULE is not None:
        return _LONGCLIP_MODULE
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    existing_model = sys.modules.get("model")
    existing_model_file = getattr(existing_model, "__file__", "") or ""
    if existing_model is not None and existing_model_file and not existing_model_file.startswith(root_str):
        sys.modules.pop("model", None)
        sys.modules.pop("model.longclip", None)
    try:
        _LONGCLIP_MODULE = importlib.import_module("model.longclip")
    except Exception as exc:  # pragma: no cover - optional external repo
        raise RuntimeError(f"Failed to import Long-CLIP from {root}: {exc}") from exc
    return _LONGCLIP_MODULE


def load_longclip_components(root: Path, checkpoint: Path) -> tuple[Any, Any, Any, Any]:
    global _LONGCLIP_MODEL, _LONGCLIP_PROCESSOR, _LONGCLIP_DEVICE
    global _LONGCLIP_ROOT_IN_USE, _LONGCLIP_CHECKPOINT_IN_USE
    validate_longclip_repo(root)
    validate_longclip_checkpoint(checkpoint)
    ensure_runtime_available()
    import torch

    module = ensure_longclip_module(root)
    if (
        _LONGCLIP_MODEL is not None
        and _LONGCLIP_PROCESSOR is not None
        and _LONGCLIP_DEVICE is not None
        and _LONGCLIP_ROOT_IN_USE == root
        and _LONGCLIP_CHECKPOINT_IN_USE == checkpoint
    ):
        return module, _LONGCLIP_MODEL, _LONGCLIP_PROCESSOR, _LONGCLIP_DEVICE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = module.load(str(checkpoint), device=device)
    model.eval()
    _LONGCLIP_MODEL = model
    _LONGCLIP_PROCESSOR = processor
    _LONGCLIP_DEVICE = device
    _LONGCLIP_ROOT_IN_USE = root
    _LONGCLIP_CHECKPOINT_IN_USE = checkpoint
    return module, model, processor, device


def release_longclip_components() -> None:
    global _LONGCLIP_MODULE, _LONGCLIP_MODEL, _LONGCLIP_PROCESSOR, _LONGCLIP_DEVICE
    global _LONGCLIP_ROOT_IN_USE, _LONGCLIP_CHECKPOINT_IN_USE
    _LONGCLIP_MODULE = None
    _LONGCLIP_MODEL = None
    _LONGCLIP_PROCESSOR = None
    _LONGCLIP_DEVICE = None
    _LONGCLIP_ROOT_IN_USE = None
    _LONGCLIP_CHECKPOINT_IN_USE = None


def _resolve_frame_path(sample: SampleEntry, frame_index: int) -> Path:
    name = sample.frame_names[frame_index]
    raw = sample.frame_dir / name
    candidates = [raw]
    if raw.suffix:
        candidates.append(raw.with_suffix(raw.suffix.lower()))
    else:
        candidates.extend(raw.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Frame image not found for {sample.dataset}/{sample.video}: {name}")


def _load_images(sample: SampleEntry, frame_indices: Sequence[int]) -> list[Any]:
    from PIL import Image

    images: list[Any] = []
    for idx in frame_indices:
        path = _resolve_frame_path(sample, int(idx))
        images.append(Image.open(path).convert("RGB"))
    return images


def _prepare_image_inputs(processor: Any, images: Sequence[Any], device: Any) -> Any:
    import torch

    try:
        processed = processor(images=images, return_tensors="pt")
    except TypeError:
        processed_items = [processor(image) for image in images]
        first = processed_items[0]
        if isinstance(first, Mapping):
            stacked = {key: torch.stack([item[key] for item in processed_items]).to(device) for key in first}
            if "pixel_values" in stacked:
                return stacked["pixel_values"]
            if "image" in stacked:
                return stacked["image"]
            return stacked
        return torch.stack(processed_items).to(device)
    if isinstance(processed, Mapping):
        if "pixel_values" in processed:
            return processed["pixel_values"].to(device)
        if "image" in processed:
            return processed["image"].to(device)
        return {key: (value.to(device) if hasattr(value, "to") else value) for key, value in processed.items()}
    return processed.to(device) if hasattr(processed, "to") else processed


def _prepare_image_inputs_parallel(
    processor: Any, images: Sequence[Any], device: Any, max_workers: int = 0
) -> Any:
    """Like _prepare_image_inputs but parallelizes per-image processing via threads.

    The CLIP processor's built-in batching path processes images sequentially
    on CPU (resize, normalize, to-tensor).  Each image is independent so we
    partition the work across threads and stack the results on GPU.
    """
    import os
    import torch
    from concurrent.futures import ThreadPoolExecutor

    if not images:
        raise ValueError("No images to process")

    # Single-image processing is cheap – only batch when there are many images
    if len(images) <= 16:
        return _prepare_image_inputs(processor, images, device)

    workers = max_workers or min(os.cpu_count() or 4, len(images))
    chunk_size = max(1, (len(images) + workers - 1) // workers)
    chunks = [images[i : i + chunk_size] for i in range(0, len(images), chunk_size)]

    def _process_chunk(chunk: list[Any]) -> Any:
        return _prepare_image_inputs(processor, chunk, device)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunk_results = list(pool.map(_process_chunk, chunks))

    if isinstance(chunk_results[0], dict):
        combined: dict[str, Any] = {}
        for key in chunk_results[0]:
            combined[key] = torch.cat([c[key] for c in chunk_results], dim=0)
        return combined
    return torch.cat(chunk_results, dim=0)


def _mosaic_images(images: Sequence[Any], groups: Sequence[tuple[int, list[int]]]) -> list[tuple[int, Any]]:
    if not groups:
        return []
    from PIL import Image

    mosaics: list[tuple[int, Any]] = []
    for center, positions in groups:
        tiles = [images[pos] for pos in positions]
        if len(tiles) == 1:
            mosaics.append((center, tiles[0]))
            continue
        widths, heights = zip(*(tile.size for tile in tiles))
        total_width = sum(widths)
        max_height = max(heights)
        mosaic = Image.new("RGB", (total_width, max_height))
        x_offset = 0
        for tile in tiles:
            mosaic.paste(tile, (x_offset, 0))
            x_offset += tile.size[0]
        mosaics.append((center, mosaic))
    return mosaics


def score_images_with_longclip(
    *,
    images: Sequence[Any],
    clauses: Sequence[str],
    frame_indices: Sequence[int],
    method: MethodConfig,
    longclip_root: Path,
    checkpoint: Path,
) -> dict[str, dict[int, float]]:
    import torch

    if not images:
        return {clause: {} for clause in clauses}
    module, model, processor, device = load_longclip_components(longclip_root, checkpoint)
    groups = build_mosaic_groups(
        list(range(len(images))),
        method.tsg_mosaic_size,
        method.tsg_mosaic_mode,
        total_frames=len(images),
        mosaic_radius=method.tsg_mosaic_radius,
    )
    mosaics = _mosaic_images(images, groups)
    if not mosaics:
        raise ValueError("No frames selected for QFrame scoring.")
    with torch.inference_mode():
        text_tokens = module.tokenize(list(clauses)).to(device)
        text_features = model.encode_text(text_tokens)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)
        image_inputs = _prepare_image_inputs(processor, [image for _, image in mosaics], device)
        if isinstance(image_inputs, Mapping):
            image_tensor = image_inputs.get("pixel_values")
            if image_tensor is None:
                image_tensor = image_inputs.get("image")
            image_features = model.encode_image(image_tensor) if image_tensor is not None else model.encode_image(**image_inputs)
        else:
            image_features = model.encode_image(image_inputs)
        image_features = torch.nn.functional.normalize(image_features, dim=-1)
        logits = text_features @ image_features.T
        probs = torch.softmax(logits, dim=1)
    score_maps: dict[str, dict[int, float]] = {}
    for clause_idx, clause in enumerate(clauses):
        score_map: dict[int, float] = {}
        for local_idx, (center_pos, _) in enumerate(mosaics):
            score_map[int(frame_indices[center_pos])] = float(probs[clause_idx, local_idx].item())
        if method.qframe_interp and len(score_map) >= 2:
            score_map = _interpolate_scores(score_map, [int(idx) for idx in frame_indices])
        score_maps[str(clause)] = score_map
    return score_maps


def _load_sample_for_batch(
    batch_idx: int,
    sample: SampleEntry,
    clauses: list[str],
    frame_indices: list[int],
    method: MethodConfig,
) -> tuple[int, list[str], list[int], list[tuple[int, Any]]] | None:
    images = _load_images(sample, frame_indices)
    if not images:
        return None
    groups = build_mosaic_groups(
        list(range(len(images))),
        method.tsg_mosaic_size,
        method.tsg_mosaic_mode,
        total_frames=len(images),
        mosaic_radius=method.tsg_mosaic_radius,
    )
    mosaics = _mosaic_images(images, groups)
    if not mosaics:
        return None
    return (batch_idx, list(clauses), list(frame_indices), mosaics)


def score_images_with_longclip_batched(
    *,
    samples_inputs: list[tuple[SampleEntry, list[str], list[int]]],
    method: MethodConfig,
    longclip_root: Path,
    checkpoint: Path,
) -> list[dict[str, dict[int, float]]]:
    import torch
    from concurrent.futures import ThreadPoolExecutor

    if not samples_inputs:
        return []

    module, model, processor, device = load_longclip_components(longclip_root, checkpoint)

    # Parallel image loading + mosaic building (I/O and PIL bound, GIL-releasing)
    worker_count = min(len(samples_inputs), os.cpu_count() or 4)
    per_sample_results: list[tuple[int, list[str], list[int], list[tuple[int, Any]]] | None]
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(
                _load_sample_for_batch,
                batch_idx,
                sample,
                clauses,
                frame_indices,
                method,
            )
            for batch_idx, (sample, clauses, frame_indices) in enumerate(samples_inputs)
        ]
        per_sample_results = [f.result() for f in futures]

    all_clauses: list[str] = []
    all_mosaics: list[tuple[int, Any]] = []
    mappings: list[SampleBatchMapping] = []

    for loaded in per_sample_results:
        if loaded is None:
            continue
        batch_idx, clauses, frame_indices, mosaics = loaded

        clause_start = len(all_clauses)
        mosaic_start = len(all_mosaics)
        all_clauses.extend(clauses)
        all_mosaics.extend(mosaics)
        mappings.append(
            SampleBatchMapping(
                sample_idx=batch_idx,
                clause_slice=slice(clause_start, len(all_clauses)),
                mosaic_slice=slice(mosaic_start, len(all_mosaics)),
                frame_indices=frame_indices,
                clauses=clauses,
            )
        )

    # Reconstruct empty results for samples with no images
    result_by_idx: dict[int, dict[str, dict[int, float]]] = {}
    for i, loaded in enumerate(per_sample_results):
        if loaded is None:
            _sample, clauses, _frame_indices = samples_inputs[i]
            result_by_idx[i] = {clause: {} for clause in clauses}

    if not all_mosaics:
        return [result_by_idx.get(i, {c: {} for c in clauses}) for i, (_s, clauses, _fi) in enumerate(samples_inputs)]

    with torch.inference_mode():
        text_tokens = module.tokenize(all_clauses).to(device)
        text_features = model.encode_text(text_tokens)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)

        mosaic_images = [image for _, image in all_mosaics]
        image_inputs = _prepare_image_inputs_parallel(processor, mosaic_images, device)
        if isinstance(image_inputs, dict):
            image_tensor = image_inputs.get("pixel_values")
            if image_tensor is None:
                image_tensor = image_inputs.get("image")
            image_features = (
                model.encode_image(image_tensor) if image_tensor is not None else model.encode_image(**image_inputs)
            )
        else:
            image_features = model.encode_image(image_inputs)
        image_features = torch.nn.functional.normalize(image_features, dim=-1)

        logits = text_features @ image_features.T
        probs = torch.softmax(logits, dim=1)

    for mapping in mappings:
        cs = mapping.clause_slice
        ms = mapping.mosaic_slice
        if cs.start == cs.stop or ms.start == ms.stop:
            result_by_idx[mapping.sample_idx] = {clause: {} for clause in mapping.clauses}
            continue

        score_maps: dict[str, dict[int, float]] = {}
        for local_clause_idx in range(cs.stop - cs.start):
            clause = mapping.clauses[local_clause_idx]
            global_clause_idx = cs.start + local_clause_idx
            score_map: dict[int, float] = {}
            for local_mosaic_idx in range(ms.stop - ms.start):
                global_mosaic_idx = ms.start + local_mosaic_idx
                _center_pos, _mosaic_img = all_mosaics[global_mosaic_idx]
                score_map[int(mapping.frame_indices[_center_pos])] = float(
                    probs[global_clause_idx, global_mosaic_idx].item()
                )
            if method.qframe_interp and len(score_map) >= 2:
                score_map = _interpolate_scores(score_map, [int(idx) for idx in mapping.frame_indices])
            score_maps[str(clause)] = score_map
        result_by_idx[mapping.sample_idx] = score_maps

    return [result_by_idx.get(i, {c: {} for c in clauses}) for i, (_s, clauses, _fi) in enumerate(samples_inputs)]


def _interpolate_scores(score_map: dict[int, float], frame_indices: list[int]) -> dict[int, float]:
    sorted_items = sorted(score_map.items())
    if len(sorted_items) == 1:
        return {idx: float(sorted_items[0][1]) for idx in frame_indices}
    interpolated: dict[int, float] = {}
    for idx in frame_indices:
        if idx in score_map:
            interpolated[idx] = float(score_map[idx])
            continue
        lower = [item for item in sorted_items if item[0] <= idx]
        upper = [item for item in sorted_items if item[0] >= idx]
        left = lower[-1] if lower else sorted_items[0]
        right = upper[0] if upper else sorted_items[-1]
        if left[0] == right[0]:
            interpolated[idx] = float(left[1])
        else:
            ratio = (idx - left[0]) / (right[0] - left[0])
            interpolated[idx] = float(left[1] + ratio * (right[1] - left[1]))
    return interpolated


@dataclass
class SampleBatchMapping:
    sample_idx: int
    clause_slice: slice
    mosaic_slice: slice
    frame_indices: list[int]
    clauses: list[str]


@dataclass
class QFrameScorer:
    method: MethodConfig
    longclip_root: Path
    checkpoint: Path

    name: str = "qframe"

    def validate(self) -> None:
        validate_longclip_repo(self.longclip_root)
        validate_longclip_checkpoint(self.checkpoint)
        ensure_runtime_available()

    def score_sample_entry(
        self,
        *,
        sample: SampleEntry,
        clauses: list[str],
        frame_indices: list[int],
    ) -> dict[str, dict[int, float]]:
        validate_longclip_repo(self.longclip_root)
        validate_longclip_checkpoint(self.checkpoint)
        images = _load_images(sample, frame_indices)
        return score_images_with_longclip(
            images=images,
            clauses=clauses,
            frame_indices=frame_indices,
            method=self.method,
            longclip_root=self.longclip_root,
            checkpoint=self.checkpoint,
        )
    def score_samples_batch(
        self,
        *,
        samples: list[tuple[SampleEntry, list[str], list[int]]],
    ) -> list[dict[str, dict[int, float]]]:
        validate_longclip_repo(self.longclip_root)
        validate_longclip_checkpoint(self.checkpoint)
        return score_images_with_longclip_batched(
            samples_inputs=samples,
            method=self.method,
            longclip_root=self.longclip_root,
            checkpoint=self.checkpoint,
        )


__all__ = [
    "DEFAULT_LONGCLIP_ROOT",
    "QFrameScorer",
    "SampleBatchMapping",
    "ensure_runtime_available",
    "release_longclip_components",
    "resolve_longclip_checkpoint",
    "resolve_longclip_root",
    "score_images_with_longclip_batched",
    "validate_longclip_checkpoint",
    "validate_longclip_repo",
]
