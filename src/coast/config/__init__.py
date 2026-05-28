from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml
from coast.models import ModelSpec


class ConfigError(ValueError):
    """Raised when a COAST config cannot be resolved safely."""


def default_mllm_chunker_generation_kwargs() -> dict[str, Any]:
    return {
        "do_sample": True,
        "top_p": 0.8,
        "top_k": 20,
        "temperature": 0.7,
        "repetition_penalty": 1.0,
        "presence_penalty": 1.5,
        "max_new_tokens": 256,
    }


@dataclass(frozen=True)
class Sam2Config:
    enabled: bool = True
    config: str = "sam2_hiera_l.yaml"
    checkpoint: str = "${model_root}/facebook/sam2-hiera-large/sam2_hiera_large.pt"
    device: str = "cuda"


@dataclass(frozen=True)
class MethodConfig:
    name: str = "coast_paper61_7"
    force_single_clause: bool = False
    frame_scorer: str = "qframe"
    qframe_interp: bool = True
    qframe_use_gumbel: bool = False
    qframe_query_aware: bool = False
    qframe_multi_res: bool = False
    tsg_stride: int = 4
    tsg_max_samples: int = 60
    tsg_mosaic_size: int = 1
    tsg_mosaic_mode: str = "center"
    tsg_mosaic_radius: int = 4
    window_select: str = "window_topk"
    top_k_windows: int = 8
    window_radius: int = 4
    window_agg_radius: int = 4
    window_agg: str = "mean"
    window_kernel: str = "uniform"
    window_nms_radius: int = 4
    multi_window_group: bool = True
    max_windows_per_clause: int = 3
    max_window_groups: int = 64
    clip_frame_count: int = 5
    clip_sampling: str = "score"
    clip_sampling_min_gap: int = 2
    max_windows_to_eval: int = 12
    order_penalty: float = 0.3
    use_mllm_chunker: bool = True
    mllm_chunker_model_key: str = "qwen3_vl_4b_instruct"
    mllm_chunker_batch_size: int = 1
    mllm_chunker_fallback_to_rule: bool = True
    mllm_chunker_generation_kwargs: dict[str, Any] = field(default_factory=default_mllm_chunker_generation_kwargs)
    mllm_chunker_attn_impl: str | None = None
    resize_long_edge: int | None = None
    baseline_mode: str | None = None  # None=normal two-stage, "uniform_prompt"=pure Sa2VA baseline


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    family: str
    split: str
    expression_templates: list[str]
    frame_templates: list[str]
    annotation_templates: list[str] = field(default_factory=list)
    split_aliases: dict[str, str] = field(default_factory=dict)
    gt_policy: str = "skip_missing_gt"
    keys_file: str | None = None


@dataclass(frozen=True)
class BackendConfig:
    name: str = "sa2va"
    stage2: str = "sa2va"
    model_path: str = "${model_root}/ByteDance/Sa2VA-Qwen3-VL-4B"
    repo_root: str = ""
    python: str = ""
    predictor_script: str = ""
    device: str = "cuda"
    cuda_visible_devices: str | None = None
    hf_offline: bool = True
    vision_pretrained: str = ""
    vision_tower: str = ""
    precision: str = "bf16"
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    worker_enabled: bool = False
    worker_max_requests: int = 128
    config_path: str = ""
    checkpoint: str = ""
    enable_amp: bool = False
    sam2: Sam2Config = field(default_factory=Sam2Config)


@dataclass(frozen=True)
class RuntimeConfig:
    eval_metrics: bool = True
    resume: bool = True
    export_visualization: bool = False
    output_layout: str = "runs/{experiment}/{run_id}"
    stage: str = "stage1"
    scoring_mode: str = "fake"
    scores_file: str | None = None
    scoring_batch_size: int = 0
    scoring_mem_safety_factor: float = 0.8
    sam2_parallel_workers: int = 0
    stage2_parallel_workers: int = 0
    sa2va_parallel_workers: int = 0
    mllm_chunker_batch_size: int = 0
    mllm_chunker_mem_safety_factor: float = 0.8


@dataclass(frozen=True)
class PathsConfig:
    data_root: str
    model_root: str
    output_root: str


@dataclass(frozen=True)
class ResolvedConfig:
    experiment: str
    method: MethodConfig
    dataset: DatasetConfig
    backend: BackendConfig
    runtime: RuntimeConfig
    paths: PathsConfig
    models: dict[str, ModelSpec] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def project_config_dir(project_root: Path) -> Path:
    return project_root / "configs"


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Missing config file: {path}")
    payload = yaml.safe_load(path.read_text()) or {}
    if not isinstance(payload, dict):
        raise ConfigError(f"Config must be a mapping: {path}")
    return payload


def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def expand_path_templates(value: Any, paths: PathsConfig) -> Any:
    if isinstance(value, str):
        return (
            value.replace("${data_root}", paths.data_root)
            .replace("${model_root}", paths.model_root)
            .replace("${output_root}", paths.output_root)
        )
    if isinstance(value, dict):
        return {k: expand_path_templates(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_path_templates(v, paths) for v in value]
    return value


def normalize_data_root(value: str) -> str:
    path = Path(value).expanduser()
    if path.name == "video_datas":
        return str(path.parent)
    return str(path)


def env_paths(env: Mapping[str, str] | None) -> PathsConfig:
    source = env or os.environ
    data_root = source.get("COAST_DATA_ROOT")
    model_root = source.get("COAST_MODEL_ROOT")
    output_root = source.get("COAST_OUTPUT_ROOT")
    missing = [
        name
        for name, value in {
            "COAST_DATA_ROOT": data_root,
            "COAST_MODEL_ROOT": model_root,
            "COAST_OUTPUT_ROOT": output_root,
        }.items()
        if not value
    ]
    if missing:
        raise ConfigError("Missing required environment paths: " + ", ".join(missing))
    return PathsConfig(
        data_root=normalize_data_root(str(data_root)),
        model_root=str(model_root),
        output_root=str(output_root),
    )


def resolve_split(dataset_payload: dict[str, Any], split: str) -> str:
    aliases = dataset_payload.get("split_aliases") or {}
    canonical = aliases.get(split, split)
    supported = set(dataset_payload.get("supported_splits") or [])
    if supported and canonical not in supported:
        raise ConfigError(f"Unsupported split {split!r} for dataset {dataset_payload.get('name')!r}")
    return canonical


def _config_path(config_dir: Path, kind: str, name: str) -> Path:
    rel = name if name.endswith(".yaml") else f"{name}.yaml"
    return config_dir / kind / rel


def load_model_registry(config_dir: Path, paths: PathsConfig) -> dict[str, ModelSpec]:
    registry_path = config_dir / "models" / "modelscope.yaml"
    if not registry_path.exists():
        return {}
    payload = expand_path_templates(load_yaml(registry_path), paths)
    models: dict[str, ModelSpec] = {}
    for key, value in payload.items():
        if not isinstance(value, Mapping):
            raise ConfigError(f"Model registry entry must be a mapping: {key}")
        models[str(key)] = ModelSpec(
            key=str(key),
            path=str(value.get("path", "")),
            files=[str(item) for item in value.get("files", [])],
            optional=bool(value.get("optional", False)),
            description=str(value.get("description", "")),
        )
    return models


def load_resolved_config(
    *,
    experiment: str | None = None,
    method: str | None = None,
    dataset: str | None = None,
    split: str | None = None,
    backend: str | None = None,
    project_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    root = (project_root or Path.cwd()).resolve()
    config_dir = project_config_dir(root)
    experiment_name = experiment or "ad_hoc"
    exp_payload: dict[str, Any] = {}
    if experiment:
        exp_payload = load_yaml(_config_path(config_dir, "experiment", experiment))
        method = method or exp_payload.get("method")
        dataset = dataset or exp_payload.get("dataset")
        split = split or exp_payload.get("split")
        backend = backend or exp_payload.get("backend")
    method = method or "coast_paper61_7"
    dataset = dataset or "mevis"
    split = split or "valid_u"
    backend = backend or "sa2va"

    paths = env_paths(env)
    method_payload = load_yaml(_config_path(config_dir, "method", method))
    dataset_payload = load_yaml(_config_path(config_dir, "dataset", dataset))
    backend_payload = load_yaml(_config_path(config_dir, "backend", backend))

    split = resolve_split(dataset_payload, split)
    method_payload = deep_merge(method_payload, exp_payload.get("method_overrides") or {})
    backend_payload = deep_merge(backend_payload, exp_payload.get("backend_overrides") or {})

    dataset_payload["split"] = split
    if exp_payload.get("keys_file"):
        dataset_payload["keys_file"] = exp_payload["keys_file"]
    dataset_payload.pop("supported_splits", None)

    backend_payload = expand_path_templates(backend_payload, paths)
    models = load_model_registry(config_dir, paths)
    runtime_payload = deep_merge(
        {
            "eval_metrics": True,
            "resume": True,
            "export_visualization": False,
            "output_layout": "runs/{experiment}/{run_id}",
            "stage": "stage1",
            "scoring_mode": "fake",
            "scores_file": None,
            "scoring_batch_size": 0,
            "scoring_mem_safety_factor": 0.8,
            "sam2_parallel_workers": 0,
            "stage2_parallel_workers": 0,
        },
        exp_payload.get("runtime") or {},
    )

    return ResolvedConfig(
        experiment=experiment_name,
        method=MethodConfig(**method_payload),
        dataset=DatasetConfig(**dataset_payload),
        backend=BackendConfig(
            name=backend_payload.get("name", backend),
            stage2=backend_payload.get("stage2", backend_payload.get("name", backend)),
            model_path=backend_payload.get("model_path", ""),
            repo_root=backend_payload.get("repo_root", ""),
            python=backend_payload.get("python", ""),
            predictor_script=backend_payload.get("predictor_script", ""),
            device=backend_payload.get("device", "cuda"),
            cuda_visible_devices=backend_payload.get("cuda_visible_devices"),
            hf_offline=bool(backend_payload.get("hf_offline", True)),
            vision_pretrained=backend_payload.get("vision_pretrained", ""),
            vision_tower=backend_payload.get("vision_tower", ""),
            precision=backend_payload.get("precision", "bf16"),
            load_in_8bit=bool(backend_payload.get("load_in_8bit", False)),
            load_in_4bit=bool(backend_payload.get("load_in_4bit", False)),
            worker_enabled=bool(backend_payload.get("worker_enabled", False)),
            worker_max_requests=int(backend_payload.get("worker_max_requests", 128) or 128),
            config_path=backend_payload.get("config_path", ""),
            checkpoint=backend_payload.get("checkpoint", ""),
            enable_amp=bool(backend_payload.get("enable_amp", False)),
            sam2=Sam2Config(**(backend_payload.get("sam2") or {})),
        ),
        runtime=RuntimeConfig(**runtime_payload),
        paths=paths,
        models=models,
    )


def write_resolved_config(config: ResolvedConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))


__all__ = [
    "BackendConfig",
    "ConfigError",
    "DatasetConfig",
    "MethodConfig",
    "PathsConfig",
    "ResolvedConfig",
    "RuntimeConfig",
    "Sam2Config",
    "load_resolved_config",
    "normalize_data_root",
    "write_resolved_config",
]
