from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any

from coast.cache import CacheManager
from coast.datasets import SampleEntry, sample_key
from coast.methods.chunking import chunk_expression

CHUNKER_CACHE_VERSION = "coast_mllm_chunker_v1"
DEFAULT_CHUNKER_GENERATION_KWARGS = {
    "do_sample": True,
    "top_p": 0.8,
    "top_k": 20,
    "temperature": 0.7,
    "repetition_penalty": 1.0,
    "presence_penalty": 1.5,
    "max_new_tokens": 256,
}
CLAUSE_SOURCE_MLLM = "mllm"
CLAUSE_SOURCE_FALLBACK = "mllm_fallback_rule"

LLM_CLAUSE_SYSTEM_PROMPT = """You are a multimodal expert who understands video frames and natural language referring expressions. Your job is to decompose a single referring sentence that may contain multiple actions into a sequence of semantically coherent action clauses.

Primary principle:
- The original referring sentence is the ground truth. You MUST preserve its meaning, main subject, and described actions. Use the images only as auxiliary context, not as a new source of events.
- Do NOT change the main target of the sentence (for example, if the sentence talks about "the bicycle", do not make the human pushing it the new target). Do not invent new entities or actions that are not clearly implied by the sentence.

Task goal:
- Given two video frames (roughly at 33% and 67% of the video) and one original referring sentence, split the sentence into several temporally ordered "action clauses".
- Each clause must contain a clear description of a candidate target entity (e.g., "the man in a red shirt", "the white dog on the right", "the bicycle that is on the move") that is a faithful rewrite of the original sentence, not a description invented only from the images.

Splitting rules:
- Use "atomic action units" as the splitting granularity: each clause should focus on one main action or state change.
- If the sentence only describes a single action, output exactly one clause that is a close rewrite of the sentence.
- If the sentence describes multiple actions connected by words like "and", "and then", "then", "before", "after", "while", etc., output one clause for each action, in temporal order.
- Even if there are no obvious conjunctions in the sentence, you must still split clearly independent actions based on their semantics.
- Do not over-split: a simple continuous action process (e.g., "walks over and stops") can be treated as a single clause; actions that are clearly independent in meaning (e.g., "walks to the table" and "picks up the cup") must be placed in different clauses.
- If the sentence only describes a static pose or state (e.g., "sitting on the chair") with no explicit motion, treat this as a valid single action clause.
- When several clauses share the same target or location (e.g., "the monkey emerging from the hole and returning inside"), repeat the necessary context so that each clause can stand alone (for example, "... returning inside the hole").

Per-clause content requirements (structured output for every clause):
- target_entity: The main referred target entity in this clause, expressed as a concise noun phrase. This should correspond to the entity mentioned in the original sentence (e.g., "the bicycle", "the monkey", "the bear on the left"), not a new entity invented from the images.
- motion: The main motion or state change of the target entity, expressed as a short verb or verb phrase. If the original sentence does not describe any motion or state change for this clause, set motion to an empty string "".
- context_entities: Other entities or locations that are relevant to understanding this clause (e.g., "the cave", "the hole", "the table", "another person at the door", "the chair on the left"), represented as a list of noun phrases. When a location or object is important for several clauses (for example, "the cave" or "the hole"), include it in context_entities for each of those clauses.
- pose_or_attributes: Important pose or attribute information of the target entity (e.g., "standing", "sitting", "facing right", "wearing a black jacket", "holding a phone"), represented as a list of short phrases. Use an empty list if none are important.
- expected_target_count: An integer representing the inferred number of target entities for this clause (e.g., 1, 2, 3). If the sentence does not specify the exact number, use 1 or a reasonable default consistent with the sentence.
- clause_text: A complete natural language description for this clause. It must be a faithful rewrite of part of the original sentence, keep the same main subject and action, and be semantically self-contained and usable on its own. Do NOT switch the subject to a different entity that only appears in the images.

Use of images:
- Use the two images only to disambiguate the scene, resolve pronouns or vague phrases, and fill in small details that are consistent with the sentence.
- Never let the images change the core meaning of the sentence. Do NOT switch the main target entity or invent new actions that are not present in the text.
- Avoid describing background details that are not mentioned or implied in the sentence.

Language:
- The original sentence may be in any language (for example, English or Chinese). Write clause_text, target_entity, motion, context_entities and pose_or_attributes in the SAME language as the original sentence.

Output format:
- You must output a single JSON object.
- Do NOT output any explanations, natural-language commentary, or Markdown code fences.
- Do NOT add any extra characters outside the JSON object (no comments, no Chinese descriptions, etc.).

The JSON top-level structure must be:
{
  "clauses": [
    {
      "id": integer index of this clause in temporal order (starting from 1),
      "target_entity": "main target entity description",
      "motion": "main motion or state change, or empty string if none",
      "context_entities": ["context entity 1", "context entity 2"],
      "pose_or_attributes": ["pose or attribute 1", "pose or attribute 2"],
      "expected_target_count": integer,
      "clause_text": "full clause text"
    }
  ]
}

If the original sentence contains only one action, clauses must contain exactly one element. If it contains multiple actions, list the clauses in temporal order."""

_MLLM_MODEL = None
_MLLM_PROCESSOR = None
_MLLM_DEVICE = None
_MLLM_CACHE_KEY: str | None = None


def _build_clause_user_prompt(expression: str) -> str:
    return (
        "Below are the task inputs. Your job is to split the sentence into action clauses and return only the JSON described in the system instructions.\n"
        "- Image A: frame around 33% of the video (first input image).\n"
        "- Image B: frame around 67% of the video (second input image).\n"
        "- Original referring sentence (this is the primary ground-truth description; do NOT change its meaning or main subject):\n"
        f"{expression.strip()}\n\n"
        "Use the sentence as the primary source of entities and actions, and use the images only as auxiliary context.\n"
        "Do not invent new subjects that are not mentioned in the sentence.\n"
        "Return only the JSON object."
    )


def select_context_frame_indices(total_frames: int) -> list[int]:
    if total_frames <= 0:
        return [0, 0]
    first = int(round((total_frames - 1) * 0.33))
    second = int(round((total_frames - 1) * 0.67))
    indices = [
        max(0, min(total_frames - 1, first)),
        max(0, min(total_frames - 1, second)),
    ]
    if total_frames > 1 and indices[0] == indices[1]:
        indices[1] = min(total_frames - 1, indices[0] + 1)
    return indices


def build_structured_clauses(sub_queries: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "id": idx + 1,
            "clause_text": clause,
            "target_entity": clause,
            "motion": "",
            "context_entities": [],
            "pose_or_attributes": [],
            "expected_target_count": 1,
        }
        for idx, clause in enumerate(sub_queries)
        if clause.strip()
    ]


def build_chunker_cache_signature(
    *,
    sample_key: str,
    sentence: str,
    frame_dir: Path,
    frame_count: int,
    context_indices: list[int],
    model_key: str,
    model_path: str,
    generation_kwargs: dict[str, Any],
    system_prompt: str,
    user_prompt_template: str,
) -> str:
    payload = {
        "v": CHUNKER_CACHE_VERSION,
        "sample_key": sample_key,
        "sentence": sentence,
        "frame_dir": str(frame_dir.resolve()),
        "frame_count": frame_count,
        "context_indices": context_indices,
        "model_key": model_key,
        "model_path": model_path,
        "generation": generation_kwargs,
        "system_prompt_sha1": hashlib.sha1(system_prompt.encode("utf-8")).hexdigest(),
        "user_prompt_sha1": hashlib.sha1(user_prompt_template.encode("utf-8")).hexdigest(),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _clean_list(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    return [str(value).strip() for value in values if str(value).strip()]


def _normalize_clause_entries(entries: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries, start=1):
        if isinstance(entry, str):
            clause_text = entry.strip()
            target_entity = clause_text
            motion = ""
            context_entities: list[str] = []
            pose_or_attributes: list[str] = []
            expected_target_count = 1
        elif isinstance(entry, dict):
            clause_text = str(entry.get("clause_text") or entry.get("text") or entry.get("clause") or "").strip()
            target_entity = str(entry.get("target_entity") or entry.get("entity") or clause_text).strip()
            motion = str(entry.get("motion") or "").strip()
            context_entities = _clean_list(entry.get("context_entities"))
            pose_or_attributes = _clean_list(entry.get("pose_or_attributes"))
            try:
                expected_target_count = int(entry.get("expected_target_count", 1) or 1)
            except Exception:
                expected_target_count = 1
        else:
            continue
        if not clause_text:
            continue
        normalized.append(
            {
                "id": int((entry.get("id") if isinstance(entry, dict) else idx) or idx),
                "clause_text": clause_text,
                "target_entity": target_entity or clause_text,
                "motion": motion,
                "context_entities": context_entities,
                "pose_or_attributes": pose_or_attributes,
                "expected_target_count": expected_target_count,
            }
        )
    return normalized


def _extract_bullets(raw: str) -> list[str]:
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        numbered = re.match(r"^\s*\d+[\).\-\]]\s*(.+)", stripped)
        if numbered and numbered.group(1).strip():
            lines.append(numbered.group(1).strip())
            continue
        if stripped.startswith("- ") or stripped.startswith("* "):
            candidate = stripped[2:].strip()
            if candidate:
                lines.append(candidate)
    return lines


def _fallback_from_expression(expression: str) -> tuple[list[str], list[dict[str, Any]], str]:
    sub_queries = chunk_expression(expression, force_single_clause=False)
    return sub_queries, build_structured_clauses(sub_queries), CLAUSE_SOURCE_FALLBACK


def _parse_clause_payload_with_source(text: str, *, expression: str) -> tuple[list[str], list[dict[str, Any]], str]:
    def _load_json_maybe(blob: str) -> Any:
        try:
            return json.loads(blob)
        except Exception:
            return None

    candidate_json = None
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        candidate_json = fence_match.group(1)
    if candidate_json is None:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            candidate_json = brace_match.group(0)
    parsed = _load_json_maybe(candidate_json) if candidate_json else None
    if parsed is None:
        parsed = _load_json_maybe(text)
    entries: list[Any] | None = None
    if isinstance(parsed, dict):
        if isinstance(parsed.get("clauses"), list):
            entries = list(parsed["clauses"])
        else:
            entries = [parsed]
    elif isinstance(parsed, list):
        entries = list(parsed)
    if entries:
        clauses = _normalize_clause_entries(entries)
        if clauses:
            return [entry["clause_text"] for entry in clauses], clauses, CLAUSE_SOURCE_MLLM
    bullets = _extract_bullets(text)
    if bullets:
        clauses = build_structured_clauses(bullets)
        return bullets, clauses, CLAUSE_SOURCE_MLLM
    matches = re.findall(r'"clause_text"\s*:\s*"([^"]+)"', text)
    if matches:
        clauses = build_structured_clauses([match.strip() for match in matches if match.strip()])
        return [entry["clause_text"] for entry in clauses], clauses, CLAUSE_SOURCE_MLLM
    return _fallback_from_expression(expression)


def parse_clause_payload(text: str, expression: str = "") -> tuple[list[str], list[dict[str, Any]]]:
    sub_queries, clauses, _source = _parse_clause_payload_with_source(text, expression=expression)
    return sub_queries, clauses


def resolve_chunker_generation_kwargs(generation_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    resolved = dict(DEFAULT_CHUNKER_GENERATION_KWARGS)
    if generation_kwargs:
        resolved.update(generation_kwargs)
    return resolved


def _resolve_generation_model(model_obj):
    if hasattr(model_obj, "generate"):
        return model_obj
    for attr in ("model", "language_model", "llm", "base_model"):
        nested = getattr(model_obj, attr, None)
        if nested is not None and hasattr(nested, "generate"):
            return nested
    raise AttributeError(f"{type(model_obj).__name__} does not expose a generate-capable model.")


def _filter_generation_kwargs_for_model(model_obj, kwargs: dict[str, Any]) -> dict[str, Any]:
    gen_model = _resolve_generation_model(model_obj)
    signature = inspect.signature(gen_model.generate)
    allowed = {key for key in signature.parameters if key != "self"}
    config_keys: set[str] = set()
    for owner in (gen_model, model_obj):
        generation_config = getattr(owner, "generation_config", None)
        if generation_config is not None:
            try:
                config_keys |= set(generation_config.to_dict().keys())
            except Exception:
                pass
    allowed |= config_keys
    return {key: value for key, value in kwargs.items() if value is not None and key in allowed}


def _load_mllm_components(model_path: str):
    global _MLLM_MODEL, _MLLM_PROCESSOR, _MLLM_DEVICE, _MLLM_CACHE_KEY
    if _MLLM_MODEL is not None and _MLLM_CACHE_KEY == model_path:
        return _MLLM_MODEL, _MLLM_PROCESSOR, _MLLM_DEVICE

    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoModelForVision2Seq,
        AutoProcessor,
    )

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    loader = AutoModelForCausalLM
    if getattr(config, "model_type", "") in {"qwen2_vl", "qwen3_vl", "qwen3vl"}:
        loader = AutoModelForImageTextToText
    kwargs = {
        "torch_dtype": "auto",
        "device_map": "auto",
        "trust_remote_code": True,
    }
    try:
        model = loader.from_pretrained(model_path, **kwargs)
    except Exception:
        model = AutoModelForVision2Seq.from_pretrained(model_path, **kwargs)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    device = None
    if hasattr(model, "device"):
        device = model.device
    else:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = None
    _MLLM_MODEL = model
    _MLLM_PROCESSOR = processor
    _MLLM_DEVICE = device
    _MLLM_CACHE_KEY = model_path
    return model, processor, device


def release_mllm_chunker_runtime() -> None:
    global _MLLM_MODEL, _MLLM_PROCESSOR, _MLLM_DEVICE, _MLLM_CACHE_KEY
    _MLLM_MODEL = None
    _MLLM_PROCESSOR = None
    _MLLM_DEVICE = None
    _MLLM_CACHE_KEY = None
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_frame_path(sample: SampleEntry, frame_index: int) -> Path:
    if frame_index < 0 or frame_index >= len(sample.frame_names):
        raise IndexError(f"Frame index out of range for {sample_key(sample)}: {frame_index}")
    name = str(sample.frame_names[frame_index])
    raw = sample.frame_dir / name
    candidates = [raw]
    if raw.suffix:
        candidates.append(raw.with_suffix(raw.suffix.lower()))
    else:
        candidates.extend(raw.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png", ".bmp"))
    stem = raw.stem
    candidates.extend(sample.frame_dir / f"{stem}{ext}" for ext in (".jpg", ".jpeg", ".png", ".bmp"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Frame image not found for {sample_key(sample)}: {name}")


def _load_context_frames(sample: SampleEntry):
    from PIL import Image

    context_indices = select_context_frame_indices(len(sample.frame_names))
    frames = []
    for index in context_indices:
        with Image.open(_resolve_frame_path(sample, index)) as image:
            frames.append(image.convert("RGB"))
    return context_indices, frames


def chunk_sample_with_mllm(
    sample: SampleEntry,
    *,
    cache: CacheManager | None,
    model_key: str,
    model_path: str,
    generation_kwargs: dict[str, Any] | None = None,
    fallback_to_rule: bool = True,
) -> tuple[list[str], list[dict[str, Any]], str]:
    generation = resolve_chunker_generation_kwargs(generation_kwargs)
    context_indices = select_context_frame_indices(len(sample.frame_names))
    signature = build_chunker_cache_signature(
        sample_key=sample_key(sample),
        sentence=sample.sentence,
        frame_dir=sample.frame_dir,
        frame_count=len(sample.frame_names),
        context_indices=context_indices,
        model_key=model_key,
        model_path=model_path,
        generation_kwargs=generation,
        system_prompt=LLM_CLAUSE_SYSTEM_PROMPT,
        user_prompt_template=_build_clause_user_prompt(sample.sentence),
    )
    if cache is not None:
        cached = cache.read_json("mllm_chunker", signature)
        if cached:
            sub_queries = [str(item).strip() for item in cached.get("sub_queries", []) if str(item).strip()]
            clauses = _normalize_clause_entries(list(cached.get("structured_clauses") or []))
            source = str(cached.get("clause_source") or CLAUSE_SOURCE_MLLM)
            if sub_queries and clauses:
                return sub_queries, clauses, source

    try:
        import torch

        _context_indices, context_frames = _load_context_frames(sample)
        model, processor, device = _load_mllm_components(model_path)
        messages = [
            {"role": "system", "content": LLM_CLAUSE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [{"type": "image", "image": image} for image in context_frames]
                + [{"type": "text", "text": _build_clause_user_prompt(sample.sentence)}],
            },
        ]
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = processor(text=[chat_text], images=context_frames, padding=True, return_tensors="pt")
        if device is not None:
            model_inputs = {key: (value.to(device) if torch.is_tensor(value) else value) for key, value in model_inputs.items()}
        filtered_generation = _filter_generation_kwargs_for_model(model, generation)
        gen_model = _resolve_generation_model(model)
        with torch.inference_mode():
            generated_ids = gen_model.generate(**model_inputs, **filtered_generation)
        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(model_inputs["input_ids"], generated_ids)]
        output_texts = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        raw_output = output_texts[0] if output_texts else ""
        sub_queries, structured_clauses, clause_source = _parse_clause_payload_with_source(raw_output, expression=sample.sentence)
    except Exception:
        if not fallback_to_rule:
            raise
        sub_queries, structured_clauses, clause_source = _fallback_from_expression(sample.sentence)
    if cache is not None:
        cache.write_json(
            "mllm_chunker",
            signature,
            {
                "signature": signature,
                "sample_key": sample_key(sample),
                "sub_queries": sub_queries,
                "structured_clauses": structured_clauses,
                "clause_source": clause_source,
            },
        )
    return sub_queries, structured_clauses, clause_source


def precompute_chunker_outputs(
    samples: list[SampleEntry],
    *,
    cache: CacheManager | None,
    model_key: str,
    model_path: str,
    batch_size: int = 1,
    generation_kwargs: dict[str, Any] | None = None,
    fallback_to_rule: bool = True,
) -> dict[str, tuple[list[str], list[dict[str, Any]], str]]:
    generation = resolve_chunker_generation_kwargs(generation_kwargs)
    outputs: dict[str, tuple[list[str], list[dict[str, Any]], str]] = {}
    pending: list[tuple[SampleEntry, str]] = []

    for sample in samples:
        key = sample_key(sample)
        context_indices = select_context_frame_indices(len(sample.frame_names))
        signature = build_chunker_cache_signature(
            sample_key=key,
            sentence=sample.sentence,
            frame_dir=sample.frame_dir,
            frame_count=len(sample.frame_names),
            context_indices=context_indices,
            model_key=model_key,
            model_path=model_path,
            generation_kwargs=generation,
            system_prompt=LLM_CLAUSE_SYSTEM_PROMPT,
            user_prompt_template=_build_clause_user_prompt(sample.sentence),
        )
        if cache is not None:
            cached = cache.read_json("mllm_chunker", signature)
            if cached:
                sub_queries = [str(item).strip() for item in cached.get("sub_queries", []) if str(item).strip()]
                clauses = _normalize_clause_entries(list(cached.get("structured_clauses") or []))
                source = str(cached.get("clause_source") or CLAUSE_SOURCE_MLLM)
                if sub_queries and clauses:
                    outputs[key] = (sub_queries, clauses, source)
                    continue
        pending.append((sample, signature))

    chunk_size = max(1, int(batch_size or 1))
    try:
        for start in range(0, len(pending), chunk_size):
            batch = pending[start : start + chunk_size]
            for sample, signature in batch:
                key = sample_key(sample)
                try:
                    result = chunk_sample_with_mllm(
                        sample,
                        cache=None,
                        model_key=model_key,
                        model_path=model_path,
                        generation_kwargs=generation,
                        fallback_to_rule=fallback_to_rule,
                    )
                except Exception:
                    if not fallback_to_rule:
                        raise
                    result = _fallback_from_expression(sample.sentence)
                outputs[key] = result
                if cache is not None:
                    cache.write_json(
                        "mllm_chunker",
                        signature,
                        {
                            "signature": signature,
                            "sample_key": key,
                            "sub_queries": result[0],
                            "structured_clauses": result[1],
                            "clause_source": result[2],
                        },
                    )
        return outputs
    finally:
        release_mllm_chunker_runtime()


__all__ = [
    "CHUNKER_CACHE_VERSION",
    "CLAUSE_SOURCE_FALLBACK",
    "CLAUSE_SOURCE_MLLM",
    "DEFAULT_CHUNKER_GENERATION_KWARGS",
    "LLM_CLAUSE_SYSTEM_PROMPT",
    "build_chunker_cache_signature",
    "build_structured_clauses",
    "chunk_sample_with_mllm",
    "precompute_chunker_outputs",
    "parse_clause_payload",
    "resolve_chunker_generation_kwargs",
    "release_mllm_chunker_runtime",
    "select_context_frame_indices",
]
