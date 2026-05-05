from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def _resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_frame_path(frame_dir: Path, name: str) -> Path:
    """Try frame directory / name with common extensions."""
    raw = frame_dir / name
    candidates = [raw]
    if raw.suffix:
        candidates.append(raw.with_suffix(raw.suffix.lower()))
    else:
        candidates.extend(raw.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Frame image not found: {raw}")


class CLIPScorer:
    """Score frames via OpenAI CLIP image-text cosine similarity.

    Model is loaded from the local path registered in modelscope.yaml
    (``openai/clip-vit-large-patch14``).
    """

    name: str = "clip"

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._device = _resolve_device()
        self._model: CLIPModel | None = None
        self._processor: CLIPProcessor | None = None

    def _ensure_loaded(self) -> tuple[CLIPModel, CLIPProcessor]:
        if self._model is None:
            self._model = CLIPModel.from_pretrained(str(self._model_path)).to(self._device).eval()
            self._processor = CLIPProcessor.from_pretrained(str(self._model_path))
        return self._model, self._processor

    def score_sample_entry(
        self,
        *,
        sample: Any,
        clauses: list[str],
        frame_indices: list[int],
    ) -> dict[str, dict[int, float]]:
        model, processor = self._ensure_loaded()
        images = [
            Image.open(_resolve_frame_path(sample.frame_dir, sample.frame_names[i])).convert("RGB")
            for i in frame_indices
        ]
        result: dict[str, dict[int, float]] = {}
        for clause in clauses:
            inputs = processor(
                text=[clause],
                images=images,
                return_tensors="pt",
                padding=True,
            ).to(self._device)
            with torch.no_grad():
                outputs = model(**inputs)
                logits_per_image = outputs.logits_per_image  # (N_frames, 1)
                scores = logits_per_image.squeeze(-1).cpu().tolist()
            result[clause] = {
                idx: float(score)
                for idx, score in zip(frame_indices, scores)
            }
        return result

    def release(self) -> None:
        if self._model is not None:
            self._model.to("cpu")
            self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["CLIPScorer"]
