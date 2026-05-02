from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coast.config import ConfigError
from coast.segmentation import normalize_masks_array

OFFICIAL_REFVOS_SEG_PROMPT_QUESTION = "<image>\n {} Please respond with a segmentation mask."

_SA2VA_CACHE: dict[Path, "Sa2VAResources"] = {}


@dataclass
class Sa2VAResources:
    model: Any
    processor: Any
    device: Any


def build_official_refvos_prompt(text: str) -> str:
    return OFFICIAL_REFVOS_SEG_PROMPT_QUESTION.format(text.strip())


def validate_sa2va_model_path(model_path: Path) -> None:
    if not model_path.exists():
        raise ConfigError(f"Sa2VA model path is missing: {model_path}")
    for name in ("config.json", "tokenizer_config.json"):
        if not (model_path / name).is_file():
            raise ConfigError(f"Sa2VA model file is missing: {model_path / name}")


def ensure_sa2va_runtime_available() -> None:
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoProcessor  # noqa: F401
        import qwen_vl_utils  # noqa: F401
    except Exception as exc:  # pragma: no cover - optional GPU/runtime dependency
        raise ConfigError(
            "Sa2VA Stage2 requires torch, transformers, and qwen-vl-utils. "
            "Run `UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh`."
        ) from exc


def load_sa2va_resources(model_path: Path) -> Sa2VAResources:
    model_path = model_path.expanduser().resolve()
    validate_sa2va_model_path(model_path)
    ensure_sa2va_runtime_available()
    if model_path in _SA2VA_CACHE:
        return _SA2VA_CACHE[model_path]

    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    resources = Sa2VAResources(model=model, processor=processor, device=device)
    _SA2VA_CACHE[model_path] = resources
    return resources


def release_sa2va_resources() -> None:
    for resources in _SA2VA_CACHE.values():
        try:
            resources.model.to("cpu")
        except Exception:
            pass
    _SA2VA_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass
class Sa2VASegmenter:
    model_path: Path
    name: str = "sa2va"

    def validate(self) -> None:
        validate_sa2va_model_path(self.model_path.expanduser())

    def predict_clip_masks(self, frames: list[Any], text: str) -> dict[str, Any]:
        if not frames:
            raise ConfigError("Sa2VA Stage2 requires at least one clip frame")
        resources = load_sa2va_resources(self.model_path)
        prompt = build_official_refvos_prompt(text)
        try:
            import torch

            with torch.inference_mode():
                result = resources.model.predict_forward(
                    video=list(frames),
                    text=prompt,
                    processor=resources.processor,
                )
        except Exception as exc:  # pragma: no cover - model runtime
            raise RuntimeError(f"Sa2VA predict_forward failed: {exc}") from exc
        masks = None
        if isinstance(result, dict) and result.get("prediction_masks"):
            masks = result["prediction_masks"][0]
        mask_array = normalize_masks_array(masks)
        if mask_array is None:
            raise RuntimeError("Sa2VA returned no valid prediction_masks")
        return {
            "masks": mask_array,
            "prediction_text": str(result.get("prediction") or "") if isinstance(result, dict) else "",
        }


__all__ = [
    "Sa2VASegmenter",
    "build_official_refvos_prompt",
    "ensure_sa2va_runtime_available",
    "load_sa2va_resources",
    "release_sa2va_resources",
    "validate_sa2va_model_path",
]
