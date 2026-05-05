from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import Blip2ForConditionalGeneration, Blip2Processor


def _resolve_frame_path(frame_dir: Path, name: str) -> Path:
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


def _resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BLIP2Scorer:
    """Score frames via BLIP2 image-text matching loss.

    Uses ``Blip2ForConditionalGeneration`` to compute the negative log-likelihood
    of the query text given each frame.  Lower loss → higher score.

    Model is loaded from the local path registered in modelscope.yaml
    (``Salesforce/blip2-opt-2.7b``).
    """

    name: str = "blip2"

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._device = _resolve_device()
        self._model: Blip2ForConditionalGeneration | None = None
        self._processor: Blip2Processor | None = None

    def _ensure_loaded(self) -> tuple[Blip2ForConditionalGeneration, Blip2Processor]:
        if self._model is None:
            self._model = (
                Blip2ForConditionalGeneration.from_pretrained(
                    str(self._model_path),
                    torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
                )
                .to(self._device)
                .eval()
            )
            self._processor = Blip2Processor.from_pretrained(str(self._model_path))
        return self._model, self._processor

    def score_sample_entry(
        self,
        *,
        sample: Any,
        clauses: list[str],
        frame_indices: list[int],
    ) -> dict[str, dict[int, float]]:
        model, processor = self._ensure_loaded()
        result: dict[str, dict[int, float]] = {}
        for clause in clauses:
            frame_scores: dict[int, float] = {}
            for idx in frame_indices:
                image = Image.open(_resolve_frame_path(sample.frame_dir, sample.frame_names[idx])).convert("RGB")
                inputs = processor(
                    images=image,
                    text=clause,
                    return_tensors="pt",
                    padding=True,
                ).to(self._device, dtype=torch.float16 if self._device == "cuda" else torch.float32)
                # BLIP2 computes conditional generation loss: -log P(text | image)
                with torch.no_grad():
                    outputs = model(**inputs, labels=inputs.input_ids)
                    loss = outputs.loss.item() if outputs.loss is not None else 1e3
                # Convert loss to similarity score (lower loss = higher score)
                frame_scores[idx] = float(-loss)
            result[clause] = frame_scores
        return result

    def release(self) -> None:
        if self._model is not None:
            self._model.to("cpu")
            self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["BLIP2Scorer"]
