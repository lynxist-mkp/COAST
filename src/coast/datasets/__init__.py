from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coast.config import ConfigError, load_yaml, normalize_data_root, project_config_dir, resolve_split

TEXT_KEYS = ("expression", "exp", "sentence", "text", "description", "content", "query", "caption")


@dataclass(frozen=True)
class SampleEntry:
    dataset: str
    video: str
    exp_id: str
    sentence: str
    frame_dir: Path
    frame_names: list[str]
    anno_ids: list[int | str] | None


@dataclass(frozen=True)
class DatasetAssetReport:
    dataset: str
    split: str
    expressions_ok: bool
    frames_ok: bool
    annotations_ok: bool
    expression_candidates: list[str]
    frame_candidates: list[str]
    annotation_candidates: list[str]


def sample_key(sample: SampleEntry) -> str:
    return f"{sample.dataset}/{sample.video}/{sample.exp_id}"


def _resolve_keys_file(keys_file: str, project_root: Path) -> Path:
    path = Path(keys_file).expanduser()
    if path.is_absolute():
        return path
    return project_root / path


def filter_samples(
    samples: list[SampleEntry],
    *,
    keys_file: str | None = None,
    project_root: Path | None = None,
    max_samples: int | None = None,
) -> list[SampleEntry]:
    filtered = list(samples)
    root = (project_root or Path.cwd()).resolve()
    if keys_file:
        path = _resolve_keys_file(keys_file, root)
        if not path.is_file():
            raise ConfigError(f"Selected keys file is missing: {path}")
        selected = {
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        filtered = [sample for sample in filtered if sample_key(sample) in selected]
    if max_samples is not None:
        if max_samples < 1:
            raise ConfigError("--max-samples must be >= 1")
        filtered = filtered[:max_samples]
    if not filtered:
        raise ConfigError("No samples remain after key/max-samples filtering")
    return filtered


def canonical_split(dataset_name: str, split: str, project_root: Path | None = None) -> str:
    root = (project_root or Path.cwd()).resolve()
    payload = load_yaml(project_config_dir(root) / "dataset" / f"{dataset_name}.yaml")
    return resolve_split(payload, split)


def extract_text(entry: MappingLike) -> str | None:
    for key in TEXT_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    sentences = entry.get("sentences")
    if isinstance(sentences, list) and sentences:
        first = sentences[0]
        if isinstance(first, str):
            return first.strip()
        if isinstance(first, dict):
            return extract_text(first)
    return None


class MappingLike(dict):
    pass


def _load_videos(dataset_root: Path, dataset_payload: dict[str, Any], split: str) -> dict[str, Any]:
    tried: list[str] = []
    for template in dataset_payload["expression_templates"]:
        candidate = dataset_root / template.format(split=split)
        tried.append(str(candidate))
        if candidate.is_file():
            content = json.loads(candidate.read_text())
            return content.get("videos", content) if isinstance(content, dict) else {str(i): v for i, v in enumerate(content)}
        if candidate.is_dir():
            json_files = sorted(candidate.glob("*.json"))
            if json_files:
                content = json.loads(json_files[0].read_text())
                return content.get("videos", content) if isinstance(content, dict) else {str(i): v for i, v in enumerate(content)}
    raise FileNotFoundError(f"Could not find expressions for {dataset_payload['name']}; tried: {tried}")


def _candidate_paths(dataset_root: Path, templates: list[str], split: str, video: str = "__COAST_VIDEO__") -> list[Path]:
    return [dataset_root / template.format(split=split, video=video) for template in templates]


def _frame_roots(dataset_root: Path, templates: list[str], split: str) -> list[Path]:
    roots: list[Path] = []
    sentinel = "__COAST_VIDEO__"
    for candidate in _candidate_paths(dataset_root, templates, split, sentinel):
        parts = list(candidate.parts)
        if sentinel in parts:
            roots.append(Path(*parts[: parts.index(sentinel)]))
        else:
            roots.append(candidate)
    return roots


def _expression_candidate_ok(path: Path) -> bool:
    if path.is_file():
        return True
    if path.is_dir():
        return any(path.glob("*.json"))
    return False


def check_dataset_assets(
    dataset_name: str,
    dataset_root: Path,
    split: str,
    *,
    project_root: Path | None = None,
) -> DatasetAssetReport:
    root = (project_root or Path.cwd()).resolve()
    payload = load_yaml(project_config_dir(root) / "dataset" / f"{dataset_name}.yaml")
    split = resolve_split(payload, split)
    normalized_root = Path(normalize_data_root(str(dataset_root)))
    expression_candidates = _candidate_paths(normalized_root, payload["expression_templates"], split)
    frame_candidates = _frame_roots(normalized_root, payload["frame_templates"], split)
    annotation_candidates = _candidate_paths(normalized_root, payload.get("annotation_templates") or [], split, "")
    return DatasetAssetReport(
        dataset=dataset_name,
        split=split,
        expressions_ok=any(_expression_candidate_ok(path) for path in expression_candidates),
        frames_ok=any(path.exists() for path in frame_candidates),
        annotations_ok=(not annotation_candidates) or any(path.exists() for path in annotation_candidates),
        expression_candidates=[str(path) for path in expression_candidates],
        frame_candidates=[str(path) for path in frame_candidates],
        annotation_candidates=[str(path) for path in annotation_candidates],
    )


def _resolve_frame_dir(dataset_root: Path, payload: dict[str, Any], split: str, video: str) -> Path | None:
    for template in payload["frame_templates"]:
        candidate = dataset_root / template.format(split=split, video=video)
        if candidate.exists():
            return candidate
    return None


def collect_samples(
    dataset_name: str,
    dataset_root: Path,
    split: str,
    *,
    project_root: Path | None = None,
) -> list[SampleEntry]:
    root = (project_root or Path.cwd()).resolve()
    dataset_root = Path(normalize_data_root(str(dataset_root)))
    payload = load_yaml(project_config_dir(root) / "dataset" / f"{dataset_name}.yaml")
    split = resolve_split(payload, split)
    videos = _load_videos(dataset_root, payload, split)
    samples: list[SampleEntry] = []
    for video, video_data in videos.items():
        if not isinstance(video_data, dict):
            continue
        frame_dir = _resolve_frame_dir(dataset_root, payload, split, str(video))
        if frame_dir is None:
            continue
        frame_names = [str(x) for x in video_data.get("frames", [])]
        expressions = video_data.get("expressions", {})
        if not isinstance(expressions, dict):
            continue
        for exp_id, raw_entry in expressions.items():
            entry = raw_entry if isinstance(raw_entry, dict) else {"expression": str(raw_entry)}
            sentence = extract_text(MappingLike(entry))
            if not sentence:
                continue
            anno_ids = entry.get("anno_id")
            if anno_ids is None:
                if "obj_id" in entry:
                    anno_ids = entry["obj_id"]
                else:
                    anno_ids = [str(exp_id)]
            samples.append(
                SampleEntry(
                    dataset=dataset_name,
                    video=str(video),
                    exp_id=str(exp_id),
                    sentence=sentence,
                    frame_dir=frame_dir,
                    frame_names=frame_names,
                    anno_ids=list(anno_ids) if isinstance(anno_ids, list) else ([anno_ids] if anno_ids is not None else None),
                )
            )
    if not samples:
        raise ConfigError(f"No samples found for {dataset_name}/{split}")
    return samples


__all__ = [
    "DatasetAssetReport",
    "SampleEntry",
    "canonical_split",
    "check_dataset_assets",
    "collect_samples",
    "filter_samples",
    "sample_key",
]
