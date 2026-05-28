from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
import json
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from time import strftime

import numpy as np

from coast.cache import (
    CacheManager,
    CacheStats,
    copy_or_link,
    file_identity,
    mask_fingerprint,
    metrics_fingerprint,
    qframe_fingerprint,
    stage1_fingerprint,
)
from coast.config import ConfigError, load_resolved_config, normalize_data_root, write_resolved_config
from coast.datasets import check_dataset_assets, collect_samples, filter_samples, sample_key
from coast.env.gpu import check_gpu_runtime
from coast.evaluation import build_ground_truth, compute_sample_metrics, load_gt_resources, resize_volume_nearest
from coast.evaluation import summarize_metrics as summarize_metric_values
from coast.methods.chunking import chunk_expression
from coast.methods.mllm_chunker import (
    chunk_sample_with_mllm,
    precompute_chunker_outputs,
    release_mllm_chunker_runtime,
)
from coast.methods.mosaic import select_sampled_positions
from coast.methods.baseline import build_baseline_stage1
from coast.methods.stage1 import (
    StageOneResult,
    artifact_name,
    build_stage1_from_scores,
    resolve_stage1_clauses,
    run_stage1,
)
from coast.models import validate_model_registry
from coast.reports import analyze_runs, write_summary
from coast.scoring import FakeScorer, JsonScoreProvider
from coast.scoring.qframe import QFrameScorer, resolve_longclip_checkpoint, resolve_longclip_root, validate_longclip_repo
from coast.segmentation import StageTwoResult, normalize_masks_array, sample_artifact_dir_name
from coast.tracking import GPUTiming, RunState
from coast.experiments import (
    ExperimentSpec,
    check_status,
    export_summary,
    export_table_sota,
    load_manifest,
    resolve_command,
    run_experiment,
)

_STAGE2_REPAIR_WORKER_CONTEXT: dict[str, object] | None = None


def build_parser() -> argparse.ArgumentParser:
    """Build the COAST CLI argument parser with all subcommands."""
    parser = argparse.ArgumentParser(prog="coast", description="COAST RefVOS experiment CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Check runtime, CUDA, and path readiness.")
    doctor.add_argument("--mock", action="store_true", help="Run CPU-safe mock checks for CI.")
    doctor.add_argument("--strict-gpu", action="store_true", help="Require the full GPU runtime stack.")
    doctor.add_argument("--experiment", default=None, help="Experiment preset, e.g. paper/mevis_v1_main.")
    doctor.add_argument("--method", default=None, help="Method preset name.")
    doctor.add_argument("--dataset", default=None, help="Dataset preset name.")
    doctor.add_argument("--split", default=None, help="Dataset split or alias.")
    doctor.add_argument("--backend", default=None, help="Backend preset name.")

    run = sub.add_parser("run", help="Resolve and run an experiment.")
    run.add_argument("--experiment", default=None, help="Experiment preset, e.g. paper/mevis_v1_main.")
    run.add_argument("--method", default=None, help="Method preset name.")
    run.add_argument("--dataset", default=None, help="Dataset preset name.")
    run.add_argument("--split", default=None, help="Dataset split or alias.")
    run.add_argument("--backend", default=None, help="Backend preset name.")
    run.add_argument("--run-id", default=None, help="Run id. Defaults to a timestamp.")
    run.add_argument("--stage", choices=["init", "stage1", "stage2"], default=None, help="Execution stage.")
    run.add_argument("--scoring-mode", choices=["fake", "from-json", "qframe", "clip", "siglip", "blip2"], default=None)
    run.add_argument("--scores-file", default=None, help="JSON scores file for --scoring-mode from-json.")
    run.add_argument("--max-samples", type=int, default=None, help="Deterministically limit selected samples.")
    run.add_argument("--ignore-missing-keys", action="store_true", help="Bypass the configured keys file for fixture/ad-hoc runs.")
    run.add_argument("--no-cache", action="store_true", help="Disable the global stage2 cache.")
    run.add_argument("--refresh-cache", action="store_true", help="Recompute and overwrite cache entries touched by this run.")
    run.add_argument("--retry-mode", choices=["none", "failed", "missing"], default="none", help="Retry only failed or missing stage2 samples from the existing run.")
    run.add_argument("--sam2-parallel-workers", type=int, default=None, help="Number of parallel SAM2 workers (0=sequential, -1=auto). Default: 0.")
    run.add_argument("--stage2-parallel-workers", type=int, default=None, help="Number of parallel Stage2 clip-mask workers (0=sequential, -1=auto). Default: 0.")
    run.add_argument("--sa2va-parallel-workers", type=int, default=None, help="Number of parallel Sa2VA workers (0=sequential, -1=auto). Default: 0.")
    run.add_argument("--mllm-chunker-batch-size", type=int, default=None, help="MLLM chunker batch size (0=auto, 1=sequential). Default: 0.")
    run.add_argument("--dry-run", action="store_true", help="Print resolved config and do not run models.")

    sweep = sub.add_parser("sweep", help="Resolve a sweep config.")
    sweep.add_argument("--sweep", required=True, help="Sweep YAML path.")
    sweep.add_argument("--dry-run", action="store_true", help="Print planned jobs.")

    analyze = sub.add_parser("analyze", help="Summarize one or more run state files/directories.")
    analyze.add_argument("--runs", nargs="+", required=True)
    analyze.add_argument("--out", default=None)

    export = sub.add_parser("export-keys", help="Export dataset sample keys.")
    export.add_argument("--dataset", required=True)
    export.add_argument("--split", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--require-gt", action="store_true", help="Export only samples with non-empty anno_id.")
    export.add_argument("--verify-mask-dict", action="store_true", help="Also require every anno_id to exist in mask_dict.")
    export.add_argument("--sort", action="store_true", help="Sort exported keys lexicographically.")

    validate = sub.add_parser("validate-keys", help="Validate a selected-key file against a dataset split.")
    validate.add_argument("--dataset", required=True)
    validate.add_argument("--split", required=True)
    validate.add_argument("--keys", required=True)

    web = sub.add_parser("web", help="Serve the COAST Web observability shell.")
    web.add_argument("--host", default="0.0.0.0", help="Bind address for the web server.")
    web.add_argument("--port", type=int, default=8123, help="Listen port for the web server.")
    web.add_argument("--reload", action="store_true")

    exp = sub.add_parser("experiments", help="Manage paper experiment registry.")
    exp_sub = exp.add_subparsers(dest="exp_action", required=True)

    exp_list = exp_sub.add_parser("list", help="List experiments from the registry.")
    exp_list.add_argument("--group", default=None, help="Filter by experiment group.")
    exp_list.add_argument("--repo", default=None, choices=["coast", "us-tsg"], help="Filter by repo.")
    exp_list.add_argument("--status", default=None, help="Filter by status (runnable, pending_migration, needs_baseline).")

    exp_show = exp_sub.add_parser("show", help="Show the resolved command for an experiment.")
    exp_show.add_argument("id", help="Experiment id.")

    exp_run = exp_sub.add_parser("run", help="Run an experiment or group of experiments.")
    exp_run.add_argument("id", nargs="?", default=None, help="Experiment id.")
    exp_run.add_argument("--group", default=None, help="Run all experiments in a group.")
    exp_run.add_argument("--all", action="store_true", dest="run_all", help="Run all runnable coast experiments.")
    exp_run.add_argument("--repo", default=None, choices=["coast", "us-tsg"], help="Limit --all to a specific repo.")
    exp_run.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    exp_run.add_argument("--max-samples", type=int, default=None, help="Limit samples per experiment (smoke testing).")
    exp_run.add_argument("--stop-on-error", action="store_true", help="Stop on first failure.")

    exp_status = exp_sub.add_parser("status", help="Show execution status of all experiments.")
    exp_status.add_argument("--group", default=None, help="Filter by experiment group.")

    exp_export = exp_sub.add_parser("export", help="Export experiment results as LaTeX tables.")
    exp_export.add_argument("--group", default=None, help="Export a specific group.")
    exp_export.add_argument("--format", default="summary", choices=["summary", "latex"], help="Output format.")
    exp_export.add_argument("--out", default=None, help="Write output to file.")

    # Extend sweep with --execute
    sweep.add_argument("--execute", action="store_true", help="Actually run the sweep jobs sequentially.")
    sweep.add_argument("--stop-on-error", action="store_true", help="Stop sweep execution on first failure.")

    return parser


def _append_run_log(path: Path, event: str, **fields: object) -> None:
    payload: dict[str, object] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
    }
    payload.update(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _stage2_sample_artifact_dir(stage2_artifact_dir: Path, key: str) -> Path:
    return stage2_artifact_dir / sample_artifact_dir_name(key)


def _stage2_sample_result_path(stage2_artifact_dir: Path, key: str) -> Path:
    return _stage2_sample_artifact_dir(stage2_artifact_dir, key) / "result.json"


def _stage2_sample_status(
    *,
    sample,
    run_dir: Path,
    stage2_artifact_dir: Path,
    metrics_path: Path,
    state: RunState,
    eval_metrics: bool,
) -> str:
    key = sample_key(sample)
    skip_reason = state.skips.get(key)
    if skip_reason and skip_reason.startswith(("stage1_failed", "stage2_failed")):
        return "failed"
    result_path = _stage2_sample_result_path(stage2_artifact_dir, key)
    if not result_path.is_file():
        if skip_reason == "missing_gt":
            return "missing_gt"
        return "pending"
    try:
        result = StageTwoResult.from_dict(json.loads(result_path.read_text()))
    except Exception:
        return "pending"
    clip_path = run_dir / result.clip_mask_path
    full_path = run_dir / result.full_mask_path if result.full_mask_path else None
    if not clip_path.is_file():
        return "pending"
    if full_path is not None and not full_path.is_file():
        return "pending"
    if skip_reason == "missing_gt":
        return "complete"
    if not eval_metrics:
        return "complete"
    metric_complete = key in state.metrics or _metric_line_exists(metrics_path, key)
    if metric_complete:
        return "complete"
    return "result_only"


def _select_stage2_execution_samples(
    *,
    samples,
    run_dir: Path,
    stage2_artifact_dir: Path,
    metrics_path: Path,
    state: RunState,
    retry_mode: str,
    eval_metrics: bool,
) -> tuple[list[object], dict[str, int]]:
    selected: list[object] = []
    stats = {
        "retry_total_count": len(samples),
        "retry_selected_count": 0,
        "retry_skipped_completed": 0,
        "retry_skipped_missing_gt": 0,
        "retry_skipped_failed": 0,
        "retry_skipped_pending": 0,
        "retry_skipped_result_only": 0,
    }
    if retry_mode == "none":
        selected.extend(samples)
        stats["retry_selected_count"] = len(samples)
        return selected, stats
    for sample in samples:
        status = _stage2_sample_status(
            sample=sample,
            run_dir=run_dir,
            stage2_artifact_dir=stage2_artifact_dir,
            metrics_path=metrics_path,
            state=state,
            eval_metrics=eval_metrics,
        )
        if retry_mode == "failed":
            if status == "failed":
                selected.append(sample)
            else:
                if status == "missing_gt":
                    stats["retry_skipped_missing_gt"] += 1
                elif status == "complete":
                    stats["retry_skipped_completed"] += 1
                elif status == "result_only":
                    stats["retry_skipped_result_only"] += 1
                else:
                    stats["retry_skipped_pending"] += 1
            continue
        if retry_mode == "missing":
            if status in {"failed", "pending", "result_only"}:
                selected.append(sample)
            else:
                if status == "missing_gt":
                    stats["retry_skipped_missing_gt"] += 1
                elif status == "complete":
                    stats["retry_skipped_completed"] += 1
                else:
                    stats["retry_skipped_pending"] += 1
            continue
        raise ConfigError(f"Unsupported retry mode: {retry_mode}")
    stats["retry_selected_count"] = len(selected)
    return selected, stats


def cmd_doctor(args: argparse.Namespace) -> int:
    """Validate the environment: paths, models, datasets, and GPU stack."""
    print("COAST doctor")
    print(f"python: {platform.python_version()}")
    if args.mock:
        print("mock: ok")
        return 0
    try:
        cfg = load_resolved_config(
            experiment=args.experiment,
            method=args.method,
            dataset=args.dataset,
            split=args.split,
            backend=args.backend,
            project_root=Path.cwd(),
        )
    except ConfigError as exc:
        print(f"config: {exc}")
        cfg = None
    for name in ("COAST_DATA_ROOT", "COAST_MODEL_ROOT", "COAST_OUTPUT_ROOT"):
        value = os.environ.get(name)
        status = "ok" if value else "missing"
        suffix = f" ({value})" if value else ""
        if name == "COAST_DATA_ROOT" and value:
            normalized = normalize_data_root(value)
            if normalized != value:
                suffix += f" normalized={normalized}"
        print(f"{name}: {status}" + suffix)
    if cfg is not None:
        for key, check in validate_model_registry(cfg.models).items():
            status = "ok" if check.ok else "missing"
            optional = " optional" if check.optional else ""
            suffix = "" if check.ok else f" missing={','.join(check.missing)}"
            print(f"model: {key}: {status}{optional} ({check.path}){suffix}")
        longclip_root = resolve_longclip_root(None)
        try:
            validate_longclip_repo(longclip_root)
            print(f"longclip_repo: ok ({longclip_root})")
        except RuntimeError as exc:
            print(f"longclip_repo: missing ({longclip_root}) {exc}")
        for dataset_name, split in (
            ("mevis", "valid_u"),
            ("davis17", "valid"),
            ("youtubevos", "valid"),
            ("revos", "valid"),
            ("long_rvos", "valid"),
        ):
            try:
                report = check_dataset_assets(dataset_name, Path(cfg.paths.data_root), split)
            except Exception as exc:
                print(f"dataset: {dataset_name}/{split}: error ({exc})")
                continue
            print(
                f"dataset: {report.dataset}/{report.split}: "
                f"expressions={'ok' if report.expressions_ok else 'missing'} "
                f"frames={'ok' if report.frames_ok else 'missing'} "
                f"annotations={'ok' if report.annotations_ok else 'missing'}"
            )
        if cfg.backend.name == "sa2va":
            try:
                from coast.segmentation.sa2va import validate_sa2va_model_path

                validate_sa2va_model_path(Path(cfg.backend.model_path))
                print(f"stage2: sa2va: ok ({cfg.backend.model_path})")
            except Exception as exc:
                print(f"stage2: sa2va: missing ({cfg.backend.model_path}) {exc}")
        elif cfg.backend.name == "lisa":
            try:
                from coast.segmentation.backends.lisa import validate_lisa_backend

                report = validate_lisa_backend(cfg)
                print(
                    "stage2: lisa: ok "
                    f"(repo={report.repo_root}, python={report.python}, script={report.predictor_script}, "
                    f"model={report.model_path}, vision_pretrained={report.vision_pretrained}, vision_tower={report.vision_tower})"
                )
            except Exception as exc:
                print(f"stage2: lisa: missing ({cfg.backend.repo_root}) {exc}")
        elif cfg.backend.name == "referdino":
            try:
                from coast.segmentation.backends.referdino import validate_referdino_backend

                report = validate_referdino_backend(cfg)
                print(
                    "stage2: referdino: ok "
                    f"(repo={report.repo_root}, python={report.python}, script={report.predictor_script}, "
                    f"config={report.config_path}, checkpoint={report.checkpoint}, runtime={report.runtime.mode})"
                )
            except Exception as exc:
                print(f"stage2: referdino: missing ({cfg.backend.repo_root}) {exc}")
        sam2_config = Path(cfg.backend.sam2.config)
        sam2_checkpoint = Path(cfg.backend.sam2.checkpoint)
        sam2_ok = sam2_config.is_file() and sam2_checkpoint.is_file()
        print(
            f"stage2: sam2: {'ok' if sam2_ok else 'missing'} "
            f"(config={sam2_config}, checkpoint={sam2_checkpoint})"
        )
        try:
            import third_parts.sam2.build_sam  # noqa: F401

            print("stage2: sam2_vendor: ok")
        except Exception as exc:
            print(f"stage2: sam2_vendor: missing ({exc})")
    try:
        import torch  # type: ignore

        print(f"torch: {torch.__version__}")
        print(f"cuda_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda: {torch.version.cuda}")
            print(f"gpu: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"torch: unavailable ({exc})")
    try:
        import flash_attn  # type: ignore  # noqa: F401

        print("flash_attn: available")
    except Exception:
        print("flash_attn: optional/unavailable")
    if args.strict_gpu:
        report = check_gpu_runtime()
        for detail in report.details:
            print(f"strict_gpu_detail: {detail}")
        if report.ok:
            print("strict_gpu: ok")
            return 0
        print("strict_gpu: failed")
        for issue in report.issues:
            print(f"strict_gpu_issue: {issue}")
        print(f"strict_gpu_recommendation: {report.recommendation}")
        return 2
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run the COAST pipeline: stage1 (scoring+windows) and/or stage2 (segmentation+propagation)."""
    cfg = load_resolved_config(
        experiment=args.experiment,
        method=args.method,
        dataset=args.dataset,
        split=args.split,
        backend=args.backend,
        project_root=Path.cwd(),
    )
    runtime_overrides = {}
    if args.stage:
        runtime_overrides["stage"] = args.stage
    if args.scoring_mode:
        runtime_overrides["scoring_mode"] = args.scoring_mode
    if args.scores_file:
        runtime_overrides["scores_file"] = args.scores_file
    if args.sam2_parallel_workers is not None:
        runtime_overrides["sam2_parallel_workers"] = args.sam2_parallel_workers
    if args.stage2_parallel_workers is not None:
        runtime_overrides["stage2_parallel_workers"] = args.stage2_parallel_workers
    elif args.sa2va_parallel_workers is not None and cfg.backend.name == "sa2va":
        runtime_overrides["stage2_parallel_workers"] = args.sa2va_parallel_workers
    if args.mllm_chunker_batch_size is not None:
        runtime_overrides["mllm_chunker_batch_size"] = args.mllm_chunker_batch_size
    if runtime_overrides:
        cfg = replace(cfg, runtime=replace(cfg.runtime, **runtime_overrides))
    if args.dry_run:
        print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
        return 0
    stage = cfg.runtime.stage
    scoring_mode = cfg.runtime.scoring_mode
    scores_file = cfg.runtime.scores_file
    _validate_mllm_chunker_preflight(cfg, stage=stage)
    scorer = _build_scorer(scoring_mode, scores_file, cfg) if stage == "stage1" or (stage == "stage2" and args.no_cache) else None
    run_id = args.run_id or strftime("%Y%m%d_%H%M%S")
    exp_name = cfg.experiment.replace("/", "_")
    run_dir = Path(cfg.paths.output_root) / exp_name / run_id
    write_resolved_config(cfg, run_dir / "config.resolved.yaml")
    samples = collect_samples(cfg.dataset.name, Path(cfg.paths.data_root), cfg.dataset.split)
    keys_file = _resolve_keys_file(cfg.dataset.keys_file, Path.cwd(), ignore_missing=args.ignore_missing_keys)
    samples = filter_samples(samples, keys_file=keys_file, project_root=Path.cwd(), max_samples=args.max_samples)
    selected = [sample_key(sample) for sample in samples]
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "selected_keys.txt").write_text("\n".join(selected) + "\n")
    (run_dir / "samples.csv").write_text(
        "key,dataset,video,exp_id,frame_dir,sentence\n"
        + "\n".join(
            f"{sample_key(sample)},{sample.dataset},{sample.video},{sample.exp_id},{sample.frame_dir},{json.dumps(sample.sentence)}"
            for sample in samples
        )
        + "\n"
    )
    (run_dir / "metrics.jsonl").touch()
    (run_dir / "summary.json").write_text(json.dumps({"count": 0, "status": "initialized"}, indent=2))
    run_log = run_dir / "logs" / "run.log"
    state_path = run_dir / "state.json"
    existing_state = RunState.load(state_path) if state_path.exists() else None
    if args.retry_mode != "none" and stage != "stage2":
        raise ConfigError("--retry-mode is only supported with --stage stage2")
    if args.retry_mode != "none":
        if not cfg.runtime.resume:
            raise ConfigError("--retry-mode requires resume=true")
        if existing_state is None:
            raise ConfigError("--retry-mode requires an existing state.json for the run-id")
        if existing_state.selected != selected:
            raise ConfigError("--retry-mode requires the same selected keys as the existing run")
        state = existing_state
    else:
        state = RunState(state_path, selected=selected)
        if cfg.runtime.resume and existing_state is not None and existing_state.selected == selected:
            state = existing_state
    execution_samples = samples
    selection_stats = {
        "retry_total_count": len(selected),
        "retry_selected_count": len(selected),
        "retry_skipped_completed": 0,
        "retry_skipped_missing_gt": 0,
        "retry_skipped_failed": 0,
        "retry_skipped_pending": 0,
        "retry_skipped_result_only": 0,
    }
    if stage == "stage2":
        execution_samples, selection_stats = _select_stage2_execution_samples(
            samples=samples,
            run_dir=run_dir,
            stage2_artifact_dir=run_dir / "artifacts" / "stage2",
            metrics_path=run_dir / "metrics.jsonl",
            state=state,
            retry_mode=args.retry_mode,
            eval_metrics=cfg.runtime.eval_metrics,
        )
    chunker_cache = CacheManager.from_paths(cfg.paths, enabled=not args.no_cache, refresh=args.refresh_cache)
    chunker_outputs = _precompute_mllm_chunker_outputs(cfg, chunker_cache, execution_samples)
    chunker_runner = _build_mllm_chunker_runner(cfg, chunker_cache, precomputed_outputs=chunker_outputs)
    _append_run_log(
        run_log,
        "run_start",
        stage=stage,
        retry_mode=args.retry_mode,
        selected_count=len(selected),
        execution_count=len(execution_samples),
    )
    _append_run_log(run_log, "retry_selection", **selection_stats)
    state.save()
    if stage == "stage1":
        _append_run_log(run_log, "stage_start", stage=stage, sample_count=len(execution_samples))
        completed, failed, selected_lengths = _run_stage1_samples(
            samples=execution_samples,
            artifact_dir=run_dir / "artifacts" / "stage1",
            state=state,
            cfg=cfg,
            scorer=scorer,
            chunker_runner=chunker_runner,
            reuse_existing=False,
        )
        _append_run_log(run_log, "stage_end", stage=stage, completed=completed, failed=failed)
        summary = {
            "count": len(selected),
            "execution_count": len(execution_samples),
            "stage": "stage1",
            "stage1_completed": completed,
            "stage1_failed": failed,
            "mean_selected_frames": (
                sum(selected_lengths) / len(selected_lengths)
                if selected_lengths
                else 0
            ),
            "method": cfg.method.name,
            "scoring_mode": scoring_mode,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps({"run_dir": str(run_dir), **summary}, indent=2, ensure_ascii=False))
        return 0
    if stage == "stage2":
        gt_resources = (
            load_gt_resources([cfg.dataset.name], Path(cfg.paths.data_root), cfg.dataset.split)
            if cfg.runtime.eval_metrics
            else {}
        )
        gpu_timing = GPUTiming()
        backend_runtime_mode = _stage2_backend_runtime_mode(cfg)
        _append_run_log(
            run_log,
            "backend_runtime",
            stage=stage,
            backend=cfg.backend.name,
            runtime_mode=backend_runtime_mode,
        )
        if args.no_cache:
            cache_stats = CacheStats(enabled=False)
            _append_run_log(run_log, "stage_start", stage=stage, sample_count=len(execution_samples), cache_enabled=False)
            stage1_completed, stage1_failed, stage2_completed, stage2_failed, missing_gt = _run_stage2_samples(
                samples=execution_samples,
                run_dir=run_dir,
                stage1_artifact_dir=run_dir / "artifacts" / "stage1",
                stage2_artifact_dir=run_dir / "artifacts" / "stage2",
                metrics_path=run_dir / "metrics.jsonl",
                state=state,
                cfg=cfg,
                scorer=scorer,
                chunker_runner=chunker_runner,
                segmenter=build_segmenter(cfg),
                gt_resources=gt_resources,
                run_log=run_log,
            )
        else:
            cache = CacheManager.from_paths(cfg.paths, refresh=args.refresh_cache)
            cache_stats = CacheStats(enabled=True)
            _append_run_log(run_log, "stage_start", stage=stage, sample_count=len(execution_samples), cache_enabled=True)
            stage1_completed, stage1_failed, stage2_completed, stage2_failed, missing_gt = _run_stage2_samples_cached(
                samples=execution_samples,
                run_dir=run_dir,
                stage1_artifact_dir=run_dir / "artifacts" / "stage1",
                stage2_artifact_dir=run_dir / "artifacts" / "stage2",
                metrics_path=run_dir / "metrics.jsonl",
                state=state,
                cfg=cfg,
                scorer_factory=lambda: _build_scorer(scoring_mode, scores_file, cfg),
                segmenter_factory=lambda: build_segmenter(cfg),
                gt_resources=gt_resources,
                cache=cache,
                cache_stats=cache_stats,
                scoring_mode=scoring_mode,
                scores_file=scores_file,
                chunker_runner=chunker_runner,
                run_log=run_log,
                gpu_timing=gpu_timing,
            )
        state.gpu_timing = gpu_timing
        state.save()
        metrics_summary = summarize_metric_values(state.metrics)
        summary = {
            "count": len(selected),
            "execution_count": len(execution_samples),
            "stage": "stage2",
            "stage1_completed": stage1_completed,
            "stage1_failed": stage1_failed,
            "stage2_completed": stage2_completed,
            "stage2_failed": stage2_failed,
            "stage2_backend": cfg.backend.name,
            "stage2_backend_runtime_mode": backend_runtime_mode,
            "sam2_enabled": bool(cfg.backend.sam2.enabled),
            "metrics_count": metrics_summary.get("count", 0),
            "missing_gt": missing_gt,
            "method": cfg.method.name,
            "scoring_mode": scoring_mode,
            "retry_mode": args.retry_mode,
            **selection_stats,
        }
        summary.update(cache_stats.to_summary())
        summary.update(gpu_timing.to_dict())
        for metric_name in ("J", "F", "J&F"):
            if metric_name in metrics_summary:
                summary[metric_name] = metrics_summary[metric_name]
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        _append_run_log(run_log, "stage_end", stage=stage, completed=stage2_completed, failed=stage2_failed, missing_gt=missing_gt)
        print(json.dumps({"run_dir": str(run_dir), **summary}, indent=2, ensure_ascii=False))
        return 1 if stage1_failed or stage2_failed else 0
    print(json.dumps({"run_dir": str(run_dir), "selected": len(selected), "status": "initialized"}, indent=2))
    return 0


def _resolve_keys_file(keys_file: str | None, project_root: Path, *, ignore_missing: bool = False) -> str | None:
    if not keys_file:
        return None
    if ignore_missing:
        return None
    path = Path(keys_file).expanduser()
    resolved = path if path.is_absolute() else project_root / path
    if resolved.is_file():
        return str(resolved)
    raise ConfigError(f"Selected keys file is missing: {resolved}")


def _build_mllm_chunker_runner(cfg, cache: CacheManager, *, precomputed_outputs=None):
    if not cfg.method.use_mllm_chunker or cfg.method.force_single_clause:
        return None
    model_key = cfg.method.mllm_chunker_model_key
    model_spec = cfg.models.get(model_key)
    if model_spec is None:
        raise ConfigError(f"MLLM chunker model key is not registered: {model_key}")
    model_path = str(model_spec.path)
    precomputed = dict(precomputed_outputs or {})
    generation_kwargs = dict(cfg.method.mllm_chunker_generation_kwargs)
    fallback_to_rule = bool(cfg.method.mllm_chunker_fallback_to_rule)
    attn_impl = cfg.method.mllm_chunker_attn_impl
    resize_long_edge = cfg.method.resize_long_edge

    def run(sample):
        key = sample_key(sample)
        if key in precomputed:
            return precomputed[key]
        return chunk_sample_with_mllm(
            sample,
            cache=cache,
            model_key=model_key,
            model_path=model_path,
            generation_kwargs=generation_kwargs,
            fallback_to_rule=fallback_to_rule,
            attn_impl=attn_impl,
            resize_long_edge=resize_long_edge,
        )

    return run


def _precompute_mllm_chunker_outputs(cfg, cache: CacheManager, samples):
    if not cfg.method.use_mllm_chunker or cfg.method.force_single_clause:
        return {}
    sample_list = list(samples)
    if not sample_list:
        return {}
    model_key = cfg.method.mllm_chunker_model_key
    model_spec = cfg.models.get(model_key)
    if model_spec is None:
        raise ConfigError(f"MLLM chunker model key is not registered: {model_key}")
    batch_size = cfg.runtime.mllm_chunker_batch_size
    if batch_size <= 0:
        try:
            from coast.env.gpu_monitor import (
                QWEN3VL_4B_MODEL_BYTES,
                get_gpu_free_memory,
            )
            free_bytes = get_gpu_free_memory()
            available = max(0, int((free_bytes - QWEN3VL_4B_MODEL_BYTES) * cfg.runtime.mllm_chunker_mem_safety_factor))
            # Conservative: ~500 MB per sample (2 frames + vision encoder activations + KV cache)
            per_sample_bytes = 500 * 1024 * 1024
            memory_based = max(1, available // per_sample_bytes)
            batch_size = max(1, min(len(sample_list), memory_based, 4))
        except Exception:
            batch_size = 1
    return precompute_chunker_outputs(
        sample_list,
        cache=cache,
        model_key=model_key,
        model_path=str(model_spec.path),
        batch_size=batch_size,
        generation_kwargs=cfg.method.mllm_chunker_generation_kwargs,
        fallback_to_rule=cfg.method.mllm_chunker_fallback_to_rule,
        attn_impl=cfg.method.mllm_chunker_attn_impl,
        resize_long_edge=cfg.method.resize_long_edge,
    )


def _validate_mllm_chunker_preflight(cfg, *, stage: str) -> None:
    if stage not in {"stage1", "stage2"}:
        return
    if not cfg.method.use_mllm_chunker or cfg.method.force_single_clause:
        return
    model_key = cfg.method.mllm_chunker_model_key
    model_spec = cfg.models.get(model_key)
    if model_spec is None:
        raise ConfigError(f"MLLM chunker model key is not registered: {model_key}")
    model_path = Path(model_spec.path)
    if not model_path.exists():
        raise ConfigError(f"MLLM chunker model is missing: {model_key} ({model_path})")
    for module_name in ("torch", "transformers", "PIL"):
        try:
            __import__(module_name)
        except Exception as exc:
            raise ConfigError(
                f"MLLM chunker runtime dependency is unavailable: {module_name} ({exc}). "
                "Run `scripts/env/sync_gpu.sh`."
            ) from exc


def _run_stage1_samples(
    *,
    samples,
    artifact_dir: Path,
    state: RunState,
    cfg,
    scorer: object,
    chunker_runner,
    reuse_existing: bool,
) -> tuple[int, int, list[int]]:
    completed = 0
    failed = 0
    selected_lengths: list[int] = []
    try:
        for sample in samples:
            key = sample_key(sample)
            artifact_path = artifact_dir / artifact_name(key)
            try:
                if reuse_existing and artifact_path.is_file():
                    result = StageOneResult.from_dict(json.loads(artifact_path.read_text()))
                else:
                    result = run_stage1(sample, method=cfg.method, scorer=scorer, chunker_runner=chunker_runner)
                    result.write_json(artifact_path)
                state.record_completed(key)
                completed += 1
                selected_lengths.append(len(result.selected_clip_indices))
            except Exception as exc:
                state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                failed += 1
        state.save()
        return completed, failed, selected_lengths
    finally:
        release_mllm_chunker_runtime()


def _resolve_frame_path(sample, frame_index: int) -> Path:
    if frame_index < 0 or frame_index >= len(sample.frame_names):
        raise IndexError(f"Frame index out of range for {sample_key(sample)}: {frame_index}")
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
    raise FileNotFoundError(f"Frame image not found for {sample_key(sample)}: {name}")


def _load_sample_frames(sample, resize_long_edge: int | None = None) -> list[object]:
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - optional GPU/runtime dependency
        raise ConfigError("Stage2 requires pillow/PIL. Run `scripts/env/sync_gpu.sh`.") from exc
    frames = []
    for idx in range(len(sample.frame_names)):
        with Image.open(_resolve_frame_path(sample, idx)) as image:
            img = image.convert("RGB")
            if resize_long_edge and resize_long_edge > 0:
                w, h = img.size
                long_edge = max(w, h)
                if long_edge > resize_long_edge:
                    scale = resize_long_edge / long_edge
                    new_size = (int(round(w * scale)), int(round(h * scale)))
                    img = img.resize(new_size, Image.BILINEAR)
            frames.append(img)
    return frames


def _run_stage2_samples(
    *,
    samples,
    run_dir: Path,
    stage1_artifact_dir: Path,
    stage2_artifact_dir: Path,
    metrics_path: Path,
    state: RunState,
    cfg,
    scorer: object,
    chunker_runner,
    segmenter,
    gt_resources: dict[str, dict],
    run_log: Path,
) -> tuple[int, int, int, int, int]:
    stage1_completed = 0
    stage1_failed = 0
    stage2_completed = 0
    stage2_failed = 0
    missing_gt = 0
    result_only_samples: list[object] = []
    try:
        for sample in samples:
            key = sample_key(sample)
            sample_dir = stage2_artifact_dir / sample_artifact_dir_name(key)
            result_path = sample_dir / "result.json"
            skip_reason = state.skips.get(key)
            status = _stage2_sample_status(
                sample=sample,
                run_dir=run_dir,
                stage2_artifact_dir=stage2_artifact_dir,
                metrics_path=metrics_path,
                state=state,
                eval_metrics=cfg.runtime.eval_metrics,
            )
            if status == "complete" and cfg.runtime.resume:
                state.record_completed(key)
                stage1_completed += 1
                stage2_completed += 1
                if skip_reason == "missing_gt":
                    missing_gt += 1
                    _append_run_log(run_log, "sample_skipped", stage="stage2", key=key, reason="missing_gt")
                else:
                    _append_run_log(run_log, "sample_reused", stage="stage2", key=key)
                continue
            if status == "result_only" and cfg.runtime.resume:
                result_only_samples.append(sample)
                continue
            try:
                stage1_artifact = stage1_artifact_dir / artifact_name(key)
                if cfg.method.baseline_mode == "uniform_prompt":
                    stage1_result = build_baseline_stage1(sample, method=cfg.method)
                    stage1_result.write_json(stage1_artifact)
                elif stage1_artifact.is_file():
                    stage1_result = StageOneResult.from_dict(json.loads(stage1_artifact.read_text()))
                else:
                    stage1_result = run_stage1(sample, method=cfg.method, scorer=scorer, chunker_runner=chunker_runner)
                    stage1_result.write_json(stage1_artifact)
            except Exception as exc:
                state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                stage1_failed += 1
                stage2_failed += 1
                continue
            stage1_completed += 1
            try:
                frames = _load_sample_frames(sample, cfg.method.resize_long_edge)
                clip_indices = [idx for idx in stage1_result.selected_clip_indices if 0 <= idx < len(frames)]
                if not clip_indices:
                    raise RuntimeError("Stage1 selected no valid clip frames")
                clip_frames = [frames[idx] for idx in clip_indices]
                prediction = segmenter.predict_clip_masks(clip_frames, sample.sentence)
                raw_masks = prediction.get("masks") if isinstance(prediction, dict) else prediction
                clip_masks = normalize_masks_array(raw_masks)
                if clip_masks is None:
                    raise RuntimeError("Stage2 backend returned invalid clip masks")
                runtime_mode = _prediction_runtime_mode(prediction, default=_stage2_backend_runtime_mode(cfg))
                sample_dir.mkdir(parents=True, exist_ok=True)
                clip_mask_path = sample_dir / "clip_masks.npy"
                np.save(clip_mask_path, clip_masks)
                full_mask_path: Path | None = None
                warnings: list[str] = []
                if cfg.backend.sam2.enabled:
                    full_masks = propagate_with_sam2(
                        frames=frames,
                        clip_indices=clip_indices,
                        clip_masks=clip_masks,
                        sam2_config=cfg.backend.sam2.config,
                        sam2_checkpoint=cfg.backend.sam2.checkpoint,
                        device=cfg.backend.sam2.device,
                    )
                    if full_masks is None:
                        raise RuntimeError("SAM2 propagation returned no full-video masks")
                    full_mask_path = sample_dir / "full_masks.npy"
                    np.save(full_mask_path, normalize_masks_array(full_masks))
                else:
                    warnings.append("sam2_disabled")
                result = StageTwoResult(
                    sample_key=key,
                    backend=cfg.backend.name,
                    backend_runtime_mode=runtime_mode,
                    stage1_artifact=str(stage1_artifact.relative_to(stage1_artifact.parents[2])),
                    clip_indices=clip_indices,
                    clip_mask_path=str(clip_mask_path.relative_to(stage1_artifact.parents[2])),
                    full_mask_path=(str(full_mask_path.relative_to(stage1_artifact.parents[2])) if full_mask_path else None),
                    prediction_text=str(prediction.get("prediction_text") or prediction.get("prediction") or "")
                    if isinstance(prediction, dict)
                    else "",
                    warnings=warnings,
                )
                result.write_json(result_path)
                state.record_completed(key)
                stage2_completed += 1
                if cfg.runtime.eval_metrics:
                    metric = _compute_stage2_metric(
                        sample=sample,
                        prediction_path=full_mask_path or clip_mask_path,
                        gt_resources=gt_resources,
                    )
                    if metric is None:
                        state.record_skip(key, "missing_gt")
                        missing_gt += 1
                        _append_run_log(run_log, "sample_skipped", stage="stage2", key=key, reason="missing_gt")
                    else:
                        if key not in state.metrics or not _metric_line_exists(metrics_path, key):
                            _append_metric(metrics_path, key, sample, metric, full_mask_path or clip_mask_path, run_dir)
                        state.record_metric(key, metric)
                _append_run_log(run_log, "sample_completed", stage="stage2", key=key)
            except Exception as exc:
                state.record_skip(key, f"stage2_failed:{_error_type_name(exc)}:{exc}")
                _append_run_log(
                    run_log,
                    "sample_failed",
                    stage="stage2",
                    key=key,
                    error_type=_error_type_name(exc),
                    error_message=str(exc),
                )
                stage2_failed += 1
        if result_only_samples:
            repaired_count, missing_gt_count, _repair_failed_count = _parallel_repair_result_only_samples(
                samples=result_only_samples,
                run_dir=run_dir,
                state=state,
                metrics_path=metrics_path,
                gt_resources=gt_resources,
                run_log=run_log,
            )
            stage1_completed += repaired_count + missing_gt_count
            stage2_completed += repaired_count + missing_gt_count
            missing_gt += missing_gt_count
        return stage1_completed, stage1_failed, stage2_completed, stage2_failed, missing_gt
    finally:
        _close_segmenter_runtime(segmenter)
        release_mllm_chunker_runtime()


def _run_stage2_samples_cached(
    *,
    samples,
    run_dir: Path,
    stage1_artifact_dir: Path,
    stage2_artifact_dir: Path,
    metrics_path: Path,
    state: RunState,
    cfg,
    scorer_factory,
    segmenter_factory,
    gt_resources: dict[str, dict],
    cache: CacheManager,
    cache_stats: CacheStats,
    scoring_mode: str,
    scores_file: str | None,
    chunker_runner,
    run_log: Path,
    gpu_timing: GPUTiming | None = None,
) -> tuple[int, int, int, int, int]:
    stage1_completed = 0
    stage1_failed = 0
    stage2_completed = 0
    stage2_failed = 0
    missing_gt = 0
    scorer = None
    segmenter = None
    contexts: list[dict[str, object]] = []
    result_only_samples: list[object] = []

    def get_scorer():
        nonlocal scorer
        if scorer is None:
            scorer = scorer_factory()
        return scorer

    def get_segmenter():
        nonlocal segmenter
        if segmenter is None:
            segmenter = segmenter_factory()
        return segmenter

    try:
        # Pass 1: collect pending samples. Cache hits are resolved inline;
        # cache misses are queued for batch scoring when the scorer supports it.
        PendingEntry = tuple  # (sample, key, clause_resolution, frame_indices, qframe_fp)
        pending_scoring: list[PendingEntry] = []

        for sample in samples:
            key = sample_key(sample)
            status = _stage2_sample_status(
                sample=sample,
                run_dir=run_dir,
                stage2_artifact_dir=stage2_artifact_dir,
                metrics_path=metrics_path,
                state=state,
                eval_metrics=cfg.runtime.eval_metrics,
            )
            if status == "complete" and cfg.runtime.resume:
                state.record_completed(key)
                stage1_completed += 1
                stage2_completed += 1
                if state.skips.get(key) == "missing_gt":
                    missing_gt += 1
                    _append_run_log(run_log, "sample_skipped", stage="stage2", key=key, reason="missing_gt")
                else:
                    _append_run_log(run_log, "sample_reused", stage="stage2", key=key)
                continue
            if status == "result_only" and cfg.runtime.resume:
                result_only_samples.append(sample)
                continue

            # Baseline fast path: skip QFrame scoring and window selection.
            if cfg.method.baseline_mode == "uniform_prompt":
                try:
                    stage1_result = build_baseline_stage1(sample, method=cfg.method)
                    stage1_result.write_json(stage1_artifact_dir / artifact_name(key))
                    # Generate a sample-unique fingerprint for downstream cache phases.
                    baseline_qframe_fp = CacheManager.fingerprint(
                        {
                            "kind": "baseline_stage1",
                            "sample_key": key,
                            "method": asdict(cfg.method),
                        }
                    )
                    stage1_fp = stage1_fingerprint(baseline_qframe_fp, cfg.method)
                    contexts.append(
                        {
                            "sample": sample,
                            "key": key,
                            "clauses": stage1_result.clauses,
                            "structured_clauses": stage1_result.structured_clauses,
                            "clause_source": stage1_result.clause_source,
                            "frame_indices": stage1_result.frame_indices,
                            "score_maps": {},
                            "qframe_fp": baseline_qframe_fp,
                            "stage1_result": stage1_result,
                            "stage1_fp": stage1_fp,
                        }
                    )
                    stage1_completed += 1
                    _append_run_log(run_log, "sample_baseline", stage="stage1", key=key)
                except Exception as exc:
                    state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                    stage1_failed += 1
                    stage2_failed += 1
                continue

            try:
                clause_resolution = resolve_stage1_clauses(sample, method=cfg.method, chunker_runner=chunker_runner)
                frame_indices = select_sampled_positions(len(sample.frame_names), cfg.method.tsg_stride, cfg.method.tsg_max_samples)
                qframe_fp = qframe_fingerprint(
                    sample=sample,
                    clauses=clause_resolution.clauses,
                    frame_indices=frame_indices,
                    method=cfg.method,
                    scoring_mode=scoring_mode,
                    scorer_identity=_scorer_identity(scoring_mode, scores_file, cfg),
                )
                score_payload = cache.read_json("qframe_scores", qframe_fp, stats=cache_stats, kind="qframe")
                _append_run_log(
                    run_log,
                    "cache_hit" if score_payload and score_payload.get("scores") is not None else "cache_miss",
                    stage="qframe_scores",
                    kind="qframe",
                    key=key,
                )
                if score_payload and score_payload.get("scores") is not None:
                    score_maps = _scores_from_json(score_payload["scores"])
                    contexts.append(
                        {
                            "sample": sample,
                            "key": key,
                            "clauses": clause_resolution.clauses,
                            "structured_clauses": clause_resolution.structured_clauses,
                            "clause_source": clause_resolution.clause_source,
                            "frame_indices": frame_indices,
                            "score_maps": score_maps,
                            "qframe_fp": qframe_fp,
                        },
                    )
                else:
                    pending_scoring.append((sample, key, clause_resolution, frame_indices, qframe_fp))
            except Exception as exc:
                state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                stage1_failed += 1
                stage2_failed += 1

        # Pass 2: batch-score pending samples. QFrameScorer supports true
        # multi-sample batching; other scorers fall back to one-at-a-time.
        _scoring_start = time.perf_counter()
        if pending_scoring:
            scorer = get_scorer()
            use_batch = scoring_mode == "qframe" and hasattr(scorer, "score_samples_batch")
            if use_batch:
                batch_size = cfg.runtime.scoring_batch_size
                if batch_size <= 0:
                    try:
                        from coast.env.gpu_monitor import (
                            compute_safe_batch_size,
                            estimate_per_sample_memory,
                            get_gpu_free_memory,
                        )

                        free_bytes = get_gpu_free_memory()
                        per_sample_costs = [
                            estimate_per_sample_memory(
                                frame_count=len(frame_indices),
                                clause_count=len(clause_resolution.clauses),
                                mosaic_size=cfg.method.tsg_mosaic_size,
                            )
                            for _sample, _key, clause_resolution, frame_indices, _fp in pending_scoring
                        ]
                        batch_size = compute_safe_batch_size(
                            per_sample_costs,
                            free_bytes,
                            0,  # free_bytes already accounts for loaded models
                            safety_factor=cfg.runtime.scoring_mem_safety_factor,
                        )
                    except Exception:
                        batch_size = 1
                _append_run_log(
                    run_log,
                    "batch_scoring",
                    stage="qframe_scores",
                    batch_size=batch_size,
                    pending_count=len(pending_scoring),
                )
                for batch_start in range(0, len(pending_scoring), batch_size):
                    batch = pending_scoring[batch_start : batch_start + batch_size]
                    batch_inputs = [
                        (sample, list(clause_resolution.clauses), list(frame_indices))
                        for sample, _key, clause_resolution, frame_indices, _fp in batch
                    ]
                    try:
                        batch_scores = scorer.score_samples_batch(samples=batch_inputs)
                    except Exception:
                        # Fall back to one-at-a-time on batch failure
                        for entry in batch:
                            sample, key, clause_resolution, frame_indices, qframe_fp = entry
                            try:
                                score_maps = _score_sample_for_cache(
                                    scorer,
                                    sample=sample,
                                    clauses=list(clause_resolution.clauses),
                                    frame_indices=list(frame_indices),
                                )
                            except Exception as exc:
                                state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                                stage1_failed += 1
                                stage2_failed += 1
                                continue
                            cache.write_json(
                                "qframe_scores",
                                qframe_fp,
                                {
                                    "fingerprint": qframe_fp,
                                    "sample_key": key,
                                    "clauses": clause_resolution.clauses,
                                    "frame_indices": frame_indices,
                                    "scores": _scores_to_json(score_maps),
                                },
                            )
                            contexts.append(
                                {
                                    "sample": sample,
                                    "key": key,
                                    "clauses": clause_resolution.clauses,
                                    "structured_clauses": clause_resolution.structured_clauses,
                                    "clause_source": clause_resolution.clause_source,
                                    "frame_indices": frame_indices,
                                    "score_maps": score_maps,
                                    "qframe_fp": qframe_fp,
                                },
                            )
                        continue
                    for idx, (entry, score_maps) in enumerate(zip(batch, batch_scores)):
                        sample, key, clause_resolution, frame_indices, qframe_fp = entry
                        cache.write_json(
                            "qframe_scores",
                            qframe_fp,
                            {
                                "fingerprint": qframe_fp,
                                "sample_key": key,
                                "clauses": clause_resolution.clauses,
                                "frame_indices": frame_indices,
                                "scores": _scores_to_json(score_maps),
                            },
                        )
                        contexts.append(
                            {
                                "sample": sample,
                                "key": key,
                                "clauses": clause_resolution.clauses,
                                "structured_clauses": clause_resolution.structured_clauses,
                                "clause_source": clause_resolution.clause_source,
                                "frame_indices": frame_indices,
                                "score_maps": score_maps,
                                "qframe_fp": qframe_fp,
                            },
                        )
            else:
                # Non-batch path: one-at-a-time scoring
                for sample, key, clause_resolution, frame_indices, qframe_fp in pending_scoring:
                    try:
                        score_maps = _score_sample_for_cache(
                            scorer,
                            sample=sample,
                            clauses=list(clause_resolution.clauses),
                            frame_indices=list(frame_indices),
                        )
                        cache.write_json(
                            "qframe_scores",
                            qframe_fp,
                            {
                                "fingerprint": qframe_fp,
                                "sample_key": key,
                                "clauses": clause_resolution.clauses,
                                "frame_indices": frame_indices,
                                "scores": _scores_to_json(score_maps),
                            },
                        )
                        contexts.append(
                            {
                                "sample": sample,
                                "key": key,
                                "clauses": clause_resolution.clauses,
                                "structured_clauses": clause_resolution.structured_clauses,
                                "clause_source": clause_resolution.clause_source,
                                "frame_indices": frame_indices,
                                "score_maps": score_maps,
                                "qframe_fp": qframe_fp,
                            },
                        )
                    except Exception as exc:
                        state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                        stage1_failed += 1
                        stage2_failed += 1

        _release_qframe_runtime()
        release_mllm_chunker_runtime()
        if scorer is not None and hasattr(scorer, "release"):
            scorer.release()
            scorer = None
        _scoring_elapsed = time.perf_counter() - _scoring_start

        if result_only_samples:
            repaired_count, missing_gt_count, _repair_failed_count = _parallel_repair_result_only_samples(
                samples=result_only_samples,
                run_dir=run_dir,
                state=state,
                metrics_path=metrics_path,
                gt_resources=gt_resources,
                run_log=run_log,
            )
            stage1_completed += repaired_count + missing_gt_count
            stage2_completed += repaired_count + missing_gt_count
            missing_gt += missing_gt_count

        # Batch pass 2: build all Stage1 plans from score caches.
        planned_contexts: list[dict[str, object]] = []
        for context in contexts:
            sample = context["sample"]
            key = str(context["key"])
            # Baseline context already has a StageOneResult; skip plan building.
            if context.get("stage1_result"):
                planned_contexts.append(context)
                continue
            try:
                stage1_fp = stage1_fingerprint(str(context["qframe_fp"]), cfg.method)
                stage1_payload = cache.read_json("stage1_plans", stage1_fp, stats=cache_stats, kind="stage1")
                if stage1_payload and stage1_payload.get("result"):
                    stage1_result = StageOneResult.from_dict(stage1_payload["result"])
                else:
                    stage1_result = build_stage1_from_scores(
                        sample=sample,
                        method=cfg.method,
                        clauses=list(context["clauses"]),
                        structured_clauses=list(context["structured_clauses"]),
                        clause_source=str(context["clause_source"]),
                        frame_indices=list(context["frame_indices"]),
                        score_maps=context["score_maps"],
                    )
                    cache.write_json(
                        "stage1_plans",
                        stage1_fp,
                        {
                            "fingerprint": stage1_fp,
                            "sample_key": key,
                            "qframe_fingerprint": str(context["qframe_fp"]),
                            "result": stage1_result.to_dict(),
                        },
                    )
                    _append_run_log(run_log, "cache_write", stage="stage1_plans", kind="stage1", key=key)
                stage1_result.write_json(stage1_artifact_dir / artifact_name(key))
                context["stage1_result"] = stage1_result
                context["stage1_fp"] = stage1_fp
                planned_contexts.append(context)
                stage1_completed += 1
            except Exception as exc:
                state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                _append_run_log(
                    run_log,
                    "sample_failed",
                    stage="stage1",
                    key=key,
                    error_type=_error_type_name(exc),
                    error_message=str(exc),
                )
                stage1_failed += 1
                stage2_failed += 1

        _stage2_start = time.perf_counter()
        clipped_contexts: list[dict[str, object]] = []
        stage2_pending: list[dict[str, object]] = []
        _stage2_parallel = cfg.runtime.stage2_parallel_workers != 0

        for context in planned_contexts:
            sample = context["sample"]
            key = str(context["key"])
            sample_dir = stage2_artifact_dir / sample_artifact_dir_name(key)
            sample_dir.mkdir(parents=True, exist_ok=True)
            try:
                stage1_result = context["stage1_result"]
                stage1_fp = str(context["stage1_fp"])
                clip_fp = mask_fingerprint("clip_mask", stage1_fp, _backend_identity(cfg))
                clip_cache_dir = cache.dir_path("clip_masks", clip_fp)
                clip_cache_mask = clip_cache_dir / "clip_masks.npy"
                clip_cache_result = clip_cache_dir / "result.json"
                clip_mask_path = sample_dir / "clip_masks.npy"
                prediction_text = ""
                runtime_mode = ""
                clip_indices = list(stage1_result.selected_clip_indices)
                if _cache_file_available(cache, clip_cache_mask, clip_cache_result, cache_stats, "clip_mask"):
                    _append_run_log(run_log, "cache_hit", stage="clip_masks", kind="clip_mask", key=key)
                    copy_or_link(clip_cache_mask, clip_mask_path)
                    clip_payload = json.loads(clip_cache_result.read_text())
                    prediction_text = str(clip_payload.get("prediction_text") or "")
                    runtime_mode = str(clip_payload.get("runtime_mode") or "")
                    clip_indices = [int(item) for item in clip_payload.get("clip_indices", clip_indices)]
                elif _stage2_parallel:
                    _append_run_log(run_log, "cache_miss", stage="clip_masks", kind="clip_mask", key=key)
                    stage2_pending.append(
                        {
                            "sample": {
                                "dataset": sample.dataset,
                                "video": sample.video,
                                "exp_id": sample.exp_id,
                                "sentence": sample.sentence,
                                "frame_dir": str(sample.frame_dir),
                                "frame_names": list(sample.frame_names),
                                "anno_ids": list(sample.anno_ids) if sample.anno_ids else None,
                            },
                            "key": key,
                            "clip_indices": clip_indices,
                            "clip_fp": clip_fp,
                            "clip_cache_dir": str(clip_cache_dir),
                            "clip_mask_path": str(clip_mask_path),
                        }
                    )
                    continue
                else:
                    _append_run_log(run_log, "cache_miss", stage="clip_masks", kind="clip_mask", key=key)
                    frames = _load_sample_frames(sample, cfg.method.resize_long_edge)
                    clip_indices = [idx for idx in clip_indices if 0 <= idx < len(frames)]
                    if not clip_indices:
                        raise RuntimeError("Stage1 selected no valid clip frames")
                    clip_frames = [frames[idx] for idx in clip_indices]
                    prediction = get_segmenter().predict_clip_masks(clip_frames, sample.sentence)
                    raw_masks = prediction.get("masks") if isinstance(prediction, dict) else prediction
                    clip_masks = normalize_masks_array(raw_masks)
                    if clip_masks is None:
                        raise RuntimeError("Stage2 backend returned invalid clip masks")
                    np.save(clip_mask_path, clip_masks)
                    prediction_text = (
                        str(prediction.get("prediction_text") or prediction.get("prediction") or "")
                        if isinstance(prediction, dict)
                        else ""
                    )
                    runtime_mode = _prediction_runtime_mode(prediction, default=_stage2_backend_runtime_mode(cfg))
                    _write_mask_cache(
                        cache_dir=clip_cache_dir,
                        mask_name="clip_masks.npy",
                        mask_array=clip_masks,
                        metadata={
                            "fingerprint": clip_fp,
                            "sample_key": key,
                            "stage1_fingerprint": stage1_fp,
                            "clip_indices": clip_indices,
                            "prediction_text": prediction_text,
                            "runtime_mode": runtime_mode,
                        },
                    )
                    _append_run_log(run_log, "cache_write", stage="clip_masks", kind="clip_mask", key=key)
                context["clip_fp"] = clip_fp
                context["clip_indices"] = clip_indices
                context["clip_mask_path"] = clip_mask_path
                context["prediction_text"] = prediction_text
                context["backend_runtime_mode"] = runtime_mode
                clipped_contexts.append(context)
            except Exception as exc:
                state.record_skip(key, f"stage2_failed:{_error_type_name(exc)}:{exc}")
                _append_run_log(
                    run_log,
                    "sample_failed",
                    stage="stage2",
                    key=key,
                    error_type=_error_type_name(exc),
                    error_message=str(exc),
                )
                stage2_failed += 1

        # Phase 3b: Parallel Stage2 clip mask execution.
        if stage2_pending:
            worker_count = cfg.runtime.stage2_parallel_workers
            if worker_count < 0:
                worker_count = _stage2_worker_count(cfg, len(stage2_pending))
            _append_run_log(
                run_log,
                "batch_stage2_backend",
                stage="clip_masks",
                backend=cfg.backend.name,
                worker_count=worker_count,
                pending_count=len(stage2_pending),
            )
            try:
                import multiprocessing
                ctx = multiprocessing.get_context("spawn")
                _stage2_chunk_size = 50
                outcomes: list[dict[str, object]] = []
                if cfg.backend.name == "sa2va":
                    initializer = _init_sa2va_worker
                    initargs = (str(cfg.backend.model_path), cfg.method.resize_long_edge)
                    worker_fn = _sa2va_clip_mask_worker
                else:
                    initializer = _init_stage2_backend_worker
                    initargs = (cfg.backend.name, _stage2_worker_cfg_payload(cfg), cfg.method.resize_long_edge)
                    worker_fn = _stage2_backend_clip_mask_worker
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=ctx,
                    initializer=initializer,
                    initargs=initargs,
                ) as pool:
                    for _chunk_start in range(0, len(stage2_pending), _stage2_chunk_size):
                        _chunk = stage2_pending[_chunk_start : _chunk_start + _stage2_chunk_size]
                        try:
                            outcomes.extend(pool.map(worker_fn, _chunk, chunksize=1))
                        except Exception:
                            for _entry in _chunk:
                                try:
                                    outcomes.append(worker_fn(_entry))
                                except Exception as _exc:
                                    outcomes.append({"status": "failed", "error_message": str(_exc)})
                # Merge parallel results back into clipped_contexts.
                for payload, outcome in zip(stage2_pending, outcomes):
                    oc_key = str(payload["key"])
                    status = str(outcome.get("status") or "")
                    if status == "ok":
                        for octx in planned_contexts:
                            if str(octx.get("key")) == oc_key:
                                octx["clip_fp"] = str(payload["clip_fp"])
                                octx["clip_indices"] = [int(i) for i in outcome.get("clip_indices", payload["clip_indices"])]
                                octx["clip_mask_path"] = Path(str(payload["clip_mask_path"]))
                                octx["prediction_text"] = str(outcome.get("prediction_text") or "")
                                octx["backend_runtime_mode"] = str(outcome.get("runtime_mode") or "")
                                clipped_contexts.append(octx)
                                _append_run_log(run_log, "cache_write", stage="clip_masks", kind="clip_mask", key=oc_key)
                                break
                    else:
                        error_msg = str(outcome.get("error_message") or status)
                        state.record_skip(oc_key, f"stage2_failed:{cfg.backend.name}:{error_msg}")
                        _append_run_log(
                            run_log, "sample_failed", stage="stage2", key=oc_key,
                            error_type=f"{cfg.backend.name}_worker_error", error_message=error_msg,
                        )
                        stage2_failed += 1
            except Exception as exc:
                for payload in stage2_pending:
                    oc_key = str(payload["key"])
                    state.record_skip(oc_key, f"stage2_failed:{_error_type_name(exc)}:{exc}")
                    _append_run_log(
                        run_log, "sample_failed", stage="stage2", key=oc_key,
                        error_type=_error_type_name(exc), error_message=str(exc),
                    )
                    stage2_failed += 1
        if cfg.backend.name == "sa2va":
            _release_sa2va_runtime()
        else:
            _close_segmenter_runtime(segmenter)
            segmenter = None
        _stage2_elapsed = time.perf_counter() - _stage2_start

        # Phase 4: SAM2 full-video propagation.
        _sam2_start = time.perf_counter()
        # Two modes: sequential (sam2_parallel_workers=0, default) and
        # parallel (sam2_parallel_workers>0 or -1 for auto) via multi-process.
        full_contexts: list[dict[str, object]] = []
        sam2_pending: list[dict[str, object]] = []
        _sam2_parallel = cfg.runtime.sam2_parallel_workers != 0

        for context in clipped_contexts:
            sample = context["sample"]
            key = str(context["key"])
            sample_dir = stage2_artifact_dir / sample_artifact_dir_name(key)
            try:
                clip_fp = str(context["clip_fp"])
                clip_indices = [int(item) for item in context["clip_indices"]]
                clip_mask_path = Path(context["clip_mask_path"])
                clip_masks = np.load(clip_mask_path)
                prediction_text = str(context.get("prediction_text") or "")
                backend_runtime_mode = str(context.get("backend_runtime_mode") or "")
                full_mask_path: Path | None = None
                warnings: list[str] = []
                full_fp = clip_fp
                if cfg.backend.sam2.enabled:
                    full_fp = mask_fingerprint(
                        "full_mask",
                        clip_fp,
                        {
                            "config": file_identity(cfg.backend.sam2.config),
                            "checkpoint": file_identity(cfg.backend.sam2.checkpoint),
                            "device": cfg.backend.sam2.device,
                        },
                    )
                    full_cache_dir = cache.dir_path("full_masks", full_fp)
                    full_cache_mask = full_cache_dir / "full_masks.npy"
                    full_cache_result = full_cache_dir / "result.json"
                    full_mask_path = sample_dir / "full_masks.npy"
                    if _cache_file_available(cache, full_cache_mask, full_cache_result, cache_stats, "full_mask"):
                        _append_run_log(run_log, "cache_hit", stage="full_masks", kind="full_mask", key=key)
                        copy_or_link(full_cache_mask, full_mask_path)
                    elif _sam2_parallel:
                        _append_run_log(run_log, "cache_miss", stage="full_masks", kind="full_mask", key=key)
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        sam2_pending.append(
                            {
                                "sample": {
                                    "dataset": sample.dataset,
                                    "video": sample.video,
                                    "exp_id": sample.exp_id,
                                    "sentence": sample.sentence,
                                    "frame_dir": str(sample.frame_dir),
                                    "frame_names": list(sample.frame_names),
                                    "anno_ids": list(sample.anno_ids) if sample.anno_ids else None,
                                },
                                "key": key,
                                "clip_indices": clip_indices,
                                "clip_mask_path": str(clip_mask_path),
                                "full_fp": full_fp,
                                "full_cache_dir": str(full_cache_dir),
                                "out_path": str(full_mask_path),
                            }
                        )
                        continue
                    else:
                        _append_run_log(run_log, "cache_miss", stage="full_masks", kind="full_mask", key=key)
                        frames = _load_sample_frames(sample, cfg.method.resize_long_edge)
                        full_masks = propagate_with_sam2(
                            frames=frames,
                            clip_indices=clip_indices,
                            clip_masks=clip_masks,
                            sam2_config=cfg.backend.sam2.config,
                            sam2_checkpoint=cfg.backend.sam2.checkpoint,
                            device=cfg.backend.sam2.device,
                        )
                        if full_masks is None:
                            raise RuntimeError("SAM2 propagation returned no full-video masks")
                        full_masks = normalize_masks_array(full_masks)
                        if full_masks is None:
                            raise RuntimeError("SAM2 propagation returned invalid full-video masks")
                        np.save(full_mask_path, full_masks)
                        _write_mask_cache(
                            cache_dir=full_cache_dir,
                            mask_name="full_masks.npy",
                            mask_array=full_masks,
                            metadata={
                                "fingerprint": full_fp,
                                "sample_key": key,
                                "clip_fingerprint": clip_fp,
                                "clip_indices": clip_indices,
                            },
                        )
                        _append_run_log(run_log, "cache_write", stage="full_masks", kind="full_mask", key=key)
                else:
                    warnings.append("sam2_disabled")

                result = StageTwoResult(
                    sample_key=key,
                    backend=cfg.backend.name,
                    backend_runtime_mode=backend_runtime_mode,
                    stage1_artifact=str((stage1_artifact_dir / artifact_name(key)).relative_to(run_dir)),
                    clip_indices=clip_indices,
                    clip_mask_path=str(clip_mask_path.relative_to(run_dir)),
                    full_mask_path=(str(full_mask_path.relative_to(run_dir)) if full_mask_path else None),
                    prediction_text=prediction_text,
                    warnings=warnings,
                )
                result.write_json(sample_dir / "result.json")
                state.record_completed(key)
                stage2_completed += 1
                context["full_fp"] = full_fp
                context["full_mask_path"] = full_mask_path
                context["warnings"] = warnings
                full_contexts.append(context)
            except Exception as exc:
                state.record_skip(key, f"stage2_failed:{_error_type_name(exc)}:{exc}")
                _append_run_log(
                    run_log,
                    "sample_failed",
                    stage="stage2",
                    key=key,
                    error_type=_error_type_name(exc),
                    error_message=str(exc),
                )
                stage2_failed += 1

        if sam2_pending:
            worker_count = cfg.runtime.sam2_parallel_workers
            if worker_count < 0:
                worker_count = _sam2_worker_count(len(sam2_pending))
            _append_run_log(
                run_log,
                "batch_sam2",
                stage="full_masks",
                worker_count=worker_count,
                pending_count=len(sam2_pending),
            )
            try:
                import multiprocessing
                ctx = multiprocessing.get_context("spawn")
                _sam2_chunk_size = 50
                outcomes: list[dict[str, object]] = []
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=ctx,
                    initializer=_init_sam2_worker,
                    initargs=(
                        str(cfg.backend.sam2.config),
                        str(cfg.backend.sam2.checkpoint),
                        cfg.backend.sam2.device,
                        True,
                        cfg.method.resize_long_edge,
                    ),
                ) as pool:
                    for _chunk_start in range(0, len(sam2_pending), _sam2_chunk_size):
                        _chunk = sam2_pending[_chunk_start : _chunk_start + _sam2_chunk_size]
                        try:
                            outcomes.extend(pool.map(_sam2_propagate_worker, _chunk, chunksize=1))
                        except Exception:
                            for _entry in _chunk:
                                try:
                                    outcomes.append(_sam2_propagate_worker(_entry))
                                except Exception as _exc:
                                    outcomes.append({"status": "failed", "error_message": str(_exc)})
            except Exception as pool_exc:
                _append_run_log(
                    run_log,
                    "sam2_pool_failed",
                    stage="full_masks",
                    error_type=type(pool_exc).__name__,
                    error_message=str(pool_exc),
                )
                # Final fallback: run each pending sample sequentially
                outcomes = []
                for entry in sam2_pending:
                    try:
                        outcomes.append(_sam2_propagate_worker(entry))
                    except Exception as _exc:
                        outcomes.append({"status": "failed", "error_message": str(_exc)})

            for entry, outcome in zip(sam2_pending, outcomes):
                key = str(entry["key"])
                sample_dir = stage2_artifact_dir / sample_artifact_dir_name(key)
                full_mask_path = Path(entry["out_path"])
                full_fp = str(entry["full_fp"])
                full_cache_dir = Path(entry["full_cache_dir"])

                if outcome.get("status") == "ok":
                    try:
                        full_masks = np.load(full_mask_path)
                        full_masks = normalize_masks_array(full_masks)
                        if full_masks is None:
                            raise RuntimeError("SAM2 worker returned invalid masks")
                        _write_mask_cache(
                            cache_dir=full_cache_dir,
                            mask_name="full_masks.npy",
                            mask_array=full_masks,
                            metadata={
                                "fingerprint": full_fp,
                                "sample_key": key,
                                "clip_fingerprint": str(entry["clip_fp"]) if "clip_fp" in entry else "",
                                "clip_indices": entry["clip_indices"],
                            },
                        )
                        _append_run_log(run_log, "cache_write", stage="full_masks", kind="full_mask", key=key)
                        # Reconstruct context for this sample
                        context_match = None
                        for ctx in clipped_contexts:
                            if str(ctx["key"]) == key:
                                context_match = ctx
                                break
                        if context_match:
                            context_match["full_fp"] = full_fp
                            context_match["full_mask_path"] = full_mask_path
                            context_match["warnings"] = context_match.get("warnings", [])
                            result = StageTwoResult(
                                sample_key=key,
                                backend=cfg.backend.name,
                                backend_runtime_mode=str(context_match.get("backend_runtime_mode") or ""),
                                stage1_artifact=str((stage1_artifact_dir / artifact_name(key)).relative_to(run_dir)),
                                clip_indices=[int(i) for i in context_match["clip_indices"]],
                                clip_mask_path=str(Path(context_match["clip_mask_path"]).relative_to(run_dir)),
                                full_mask_path=str(full_mask_path.relative_to(run_dir)),
                                prediction_text=str(context_match.get("prediction_text") or ""),
                                warnings=context_match.get("warnings", []),
                            )
                            result.write_json(sample_dir / "result.json")
                            state.record_completed(key)
                            stage2_completed += 1
                            full_contexts.append(context_match)
                    except Exception as exc:
                        state.record_skip(key, f"stage2_failed:{_error_type_name(exc)}:{exc}")
                        stage2_failed += 1
                else:
                    error_msg = str(outcome.get("error", "sam2 worker failed"))
                    state.record_skip(key, f"stage2_failed:sam2_worker:{error_msg}")
                    stage2_failed += 1

        _sam2_elapsed = time.perf_counter() - _sam2_start
        if gpu_timing is not None:
            gpu_timing.scoring_s = _scoring_elapsed
            gpu_timing.sa2va_s = _stage2_elapsed
            gpu_timing.sam2_s = _sam2_elapsed

        if cfg.runtime.eval_metrics:
            for context in full_contexts:
                sample = context["sample"]
                key = str(context["key"])
                clip_mask_path = Path(context["clip_mask_path"])
                full_mask_path = context["full_mask_path"]
                prediction_path = full_mask_path or clip_mask_path
                metric_fp = metrics_fingerprint(str(context["full_fp"]), _gt_identity(sample, cfg))
                metric_payload = cache.read_json("metrics", metric_fp, stats=cache_stats, kind="metrics")
                _append_run_log(
                    run_log,
                    "cache_hit" if metric_payload and metric_payload.get("metric") else "cache_miss",
                    stage="metrics",
                    kind="metrics",
                    key=key,
                )
                if metric_payload and metric_payload.get("metric"):
                    metric = {name: float(value) for name, value in metric_payload["metric"].items()}
                else:
                    metric = _compute_stage2_metric(
                        sample=sample,
                        prediction_path=prediction_path,
                        gt_resources=gt_resources,
                    )
                    if metric is not None:
                        cache.write_json(
                            "metrics",
                            metric_fp,
                            {
                                "fingerprint": metric_fp,
                                "sample_key": key,
                                "full_mask_fingerprint": str(context["full_fp"]),
                                "metric": metric,
                            },
                        )
                        _append_run_log(run_log, "cache_write", stage="metrics", kind="metrics", key=key)
                if metric is None:
                    state.record_skip(key, "missing_gt")
                    missing_gt += 1
                    _append_run_log(run_log, "sample_skipped", stage="stage2", key=key, reason="missing_gt")
                else:
                    if key not in state.metrics or not _metric_line_exists(metrics_path, key):
                        _append_metric(metrics_path, key, sample, metric, prediction_path, run_dir)
                    state.record_metric(key, metric)
                    _append_run_log(run_log, "sample_completed", stage="stage2", key=key)
        return stage1_completed, stage1_failed, stage2_completed, stage2_failed, missing_gt
    finally:
        release_mllm_chunker_runtime()


def _cached_stage1_result(
    *,
    sample,
    stage1_artifact_dir: Path,
    cfg,
    scoring_mode: str,
    scores_file: str | None,
    scorer_factory,
    cache: CacheManager,
    cache_stats: CacheStats,
) -> tuple[StageOneResult, str]:
    key = sample_key(sample)
    clauses = chunk_expression(sample.sentence, force_single_clause=cfg.method.force_single_clause)
    frame_indices = select_sampled_positions(len(sample.frame_names), cfg.method.tsg_stride, cfg.method.tsg_max_samples)
    qframe_fp = qframe_fingerprint(
        sample=sample,
        clauses=clauses,
        frame_indices=frame_indices,
        method=cfg.method,
        scoring_mode=scoring_mode,
        scorer_identity=_scorer_identity(scoring_mode, scores_file, cfg),
    )
    score_payload = cache.read_json("qframe_scores", qframe_fp, stats=cache_stats, kind="qframe")
    if score_payload and score_payload.get("scores") is not None:
        score_maps = _scores_from_json(score_payload["scores"])
    else:
        score_maps = _score_sample_for_cache(
            scorer_factory(),
            sample=sample,
            clauses=clauses,
            frame_indices=frame_indices,
        )
        cache.write_json(
            "qframe_scores",
            qframe_fp,
            {
                "fingerprint": qframe_fp,
                "sample_key": key,
                "clauses": clauses,
                "frame_indices": frame_indices,
                "scores": _scores_to_json(score_maps),
            },
        )

    stage1_fp = stage1_fingerprint(qframe_fp, cfg.method)
    stage1_payload = cache.read_json("stage1_plans", stage1_fp, stats=cache_stats, kind="stage1")
    if stage1_payload and stage1_payload.get("result"):
        result = StageOneResult.from_dict(stage1_payload["result"])
    else:
        result = build_stage1_from_scores(
            sample=sample,
            method=cfg.method,
            clauses=clauses,
            frame_indices=frame_indices,
            score_maps=score_maps,
        )
        cache.write_json(
            "stage1_plans",
            stage1_fp,
            {
                "fingerprint": stage1_fp,
                "sample_key": key,
                "qframe_fingerprint": qframe_fp,
                "result": result.to_dict(),
            },
        )
    result.write_json(stage1_artifact_dir / artifact_name(key))
    return result, stage1_fp


def _cache_file_available(cache: CacheManager, mask_path: Path, metadata_path: Path, stats: CacheStats, kind: str) -> bool:
    if not cache.enabled:
        stats.miss()
        return False
    if cache.refresh:
        stats.refresh()
        return False
    if mask_path.is_file() and metadata_path.is_file():
        stats.hit(kind)
        return True
    stats.miss()
    return False


def _release_qframe_runtime() -> None:
    try:
        from coast.scoring.qframe import release_longclip_components

        release_longclip_components()
    except Exception:
        pass


def _release_sa2va_runtime() -> None:
    try:
        from coast.segmentation.sa2va import release_sa2va_resources

        release_sa2va_resources()
    except Exception:
        pass


def _close_segmenter_runtime(segmenter: object | None) -> None:
    if segmenter is None:
        return
    close = getattr(segmenter, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _write_mask_cache(*, cache_dir: Path, mask_name: str, mask_array: np.ndarray, metadata: dict[str, object]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / mask_name, mask_array)
    (cache_dir / "result.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))


_BACKEND_IDENTITY_CACHE: dict[str, object] | None = None


def _backend_identity(cfg) -> dict[str, object]:
    global _BACKEND_IDENTITY_CACHE
    if _BACKEND_IDENTITY_CACHE is not None:
        return dict(_BACKEND_IDENTITY_CACHE)
    backend = cfg.backend
    identity: dict[str, object] = {
        "name": backend.name,
        "stage2": backend.stage2,
        "device": backend.device,
        "cuda_visible_devices": backend.cuda_visible_devices,
        "hf_offline": backend.hf_offline,
    }
    if backend.name == "sa2va":
        identity["model_path"] = file_identity(backend.model_path)
    elif backend.name == "lisa":
        identity["repo_root"] = file_identity(backend.repo_root)
        identity["python"] = file_identity(backend.python)
        identity["predictor_script"] = file_identity(backend.predictor_script)
        identity["model_path"] = file_identity(backend.model_path)
        identity["vision_pretrained"] = file_identity(backend.vision_pretrained)
        identity["vision_tower"] = file_identity(backend.vision_tower)
        identity["precision"] = backend.precision
        identity["load_in_8bit"] = backend.load_in_8bit
        identity["load_in_4bit"] = backend.load_in_4bit
        identity["worker_enabled"] = backend.worker_enabled
        identity["worker_max_requests"] = backend.worker_max_requests
    elif backend.name == "referdino":
        try:
            from coast.segmentation.backends.referdino import resolve_referdino_paths, validate_referdino_backend

            config_path, checkpoint_path = resolve_referdino_paths(cfg)
            runtime_mode = validate_referdino_backend(cfg).runtime.mode
        except Exception:
            config_path = backend.config_path
            checkpoint_path = backend.checkpoint
            runtime_mode = "broken"
        identity["repo_root"] = file_identity(backend.repo_root)
        identity["python"] = file_identity(backend.python)
        identity["predictor_script"] = file_identity(backend.predictor_script)
        identity["config_path"] = file_identity(config_path)
        identity["checkpoint"] = file_identity(checkpoint_path)
        identity["enable_amp"] = backend.enable_amp
        identity["runtime_mode"] = runtime_mode
    else:
        identity["model_path"] = file_identity(backend.model_path)
    _BACKEND_IDENTITY_CACHE = dict(identity)
    return identity


def _stage2_worker_count(cfg, job_count: int) -> int:
    if job_count < 1:
        return 0
    if cfg.backend.name == "sa2va":
        return _sa2va_worker_count(job_count)
    if cfg.backend.name == "referdino":
        try:
            import torch as _torch
            from coast.env.gpu_monitor import REFERDINO_MODEL_BYTES, get_gpu_free_memory

            _num_gpus = _torch.cuda.device_count()
            free_bytes = get_gpu_free_memory()
            per_worker_bytes = REFERDINO_MODEL_BYTES + int(1.5 * 1024**3)
            available = int(free_bytes * 0.8)
            workers_by_memory = max(1, available // per_worker_bytes)
            max_per_gpu = 3
            max_by_memory = min(workers_by_memory, max_per_gpu * _num_gpus)
        except Exception:
            max_by_memory = 2
        return max(1, min(job_count, max_by_memory, os.cpu_count() or 4))
    try:
        import torch as _torch

        gpu_count = max(1, _torch.cuda.device_count())
        return max(1, min(job_count, gpu_count))
    except Exception:
        return max(1, min(job_count, os.cpu_count() or 8))


def _stage2_worker_cfg_payload(cfg) -> dict[str, object]:
    return {
        "backend": asdict(cfg.backend),
        "dataset": {
            "name": cfg.dataset.name,
            "family": cfg.dataset.family,
        },
    }


def _scorer_identity(scoring_mode: str, scores_file: str | None, cfg) -> dict[str, object]:
    if scoring_mode == "qframe":
        longclip_spec = cfg.models.get("longclip_l")
        checkpoint = resolve_longclip_checkpoint(longclip_spec.path if longclip_spec else None)
        return {
            "mode": "qframe",
            "checkpoint": file_identity(checkpoint),
            "longclip_root": str(resolve_longclip_root(None)),
        }
    if scoring_mode == "from-json":
        return {"mode": "from-json", "scores_file": file_identity(scores_file)}
    return {"mode": scoring_mode}


def _score_sample_for_cache(
    scorer: object,
    *,
    sample,
    clauses: list[str],
    frame_indices: list[int],
) -> dict[str, dict[int, float]]:
    frame_count = len(sample.frame_names)
    if hasattr(scorer, "score_sample_entry"):
        return scorer.score_sample_entry(sample=sample, clauses=clauses, frame_indices=frame_indices)
    if hasattr(scorer, "score_sample"):
        return scorer.score_sample(
            sample_key=sample_key(sample),
            clauses=clauses,
            frame_count=frame_count,
            frame_indices=frame_indices,
        )
    if hasattr(scorer, "score"):
        return {
            clause: {
                idx: float(score)
                for idx, score in zip(frame_indices, scorer.score(frame_indices, clause))
            }
            for clause in clauses
        }
    raise TypeError(f"Unsupported scorer object: {type(scorer).__name__}")


def _scores_to_json(scores: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
    return {
        str(clause): {str(idx): float(value) for idx, value in frame_scores.items()}
        for clause, frame_scores in scores.items()
    }


def _scores_from_json(payload: dict[str, dict[str, float]]) -> dict[str, dict[int, float]]:
    return {
        str(clause): {int(idx): float(value) for idx, value in frame_scores.items()}
        for clause, frame_scores in payload.items()
    }


def _gt_identity(sample, cfg) -> dict[str, object]:
    dataset_dir = Path(cfg.paths.data_root) / "video_datas" / sample.dataset / cfg.dataset.split
    return {
        "dataset": sample.dataset,
        "split": cfg.dataset.split,
        "sample_key": sample_key(sample),
        "anno_ids": sample.anno_ids,
        "mask_dict_json": file_identity(dataset_dir / "mask_dict.json"),
        "mask_dict_pkl": file_identity(dataset_dir / "mask_dict.pkl"),
    }


def _compute_stage2_metric(*, sample, prediction_path: Path, gt_resources: dict[str, dict]) -> dict[str, float] | None:
    gt = build_ground_truth(sample, gt_resources.get(sample.dataset))
    if gt is None:
        return None
    pred = np.load(prediction_path)
    pred = resize_volume_nearest(pred, int(gt.shape[1]), int(gt.shape[2]))
    if pred.shape[0] != gt.shape[0]:
        return None
    return compute_sample_metrics(gt, pred)


_SAM2_WORKER_CONTEXT: dict[str, object] | None = None


def _init_sam2_worker(
    sam2_config: str,
    sam2_checkpoint: str,
    device: str,
    apply_postprocessing: bool,
    resize_long_edge: int | None = None,
) -> None:
    global _SAM2_WORKER_CONTEXT
    import os as _os
    import torch as _torch

    _num_gpus = _torch.cuda.device_count()
    _needed = 8 * 1024**3  # SAM2 model + frames ≈ 8GB
    _gpu_id = 0
    _start = _os.getpid() % _num_gpus
    for _offset in range(_num_gpus):
        _g = (_start + _offset) % _num_gpus
        _free, _ = _torch.cuda.mem_get_info(_g)
        if _free >= _needed:
            _gpu_id = _g
            break
    _torch.cuda.set_device(_gpu_id)
    _SAM2_WORKER_CONTEXT = {
        "sam2_config": sam2_config,
        "sam2_checkpoint": sam2_checkpoint,
        "device": f"cuda:{_gpu_id}" if _num_gpus > 1 else device,
        "apply_postprocessing": apply_postprocessing,
        "resize_long_edge": resize_long_edge,
    }


def _sam2_propagate_worker(payload: dict[str, object]) -> dict[str, object]:
    from coast.datasets import SampleEntry
    from coast.segmentation.sam2 import propagate_with_sam2, resize_mask, normalize_masks_array, dump_frames_to_tempdir
    from third_parts.sam2.build_sam import build_sam2_video_predictor
    import shutil as _shutil

    ctx = _SAM2_WORKER_CONTEXT
    if ctx is None:
        raise RuntimeError("SAM2 worker context not initialized")

    sample_dict = payload["sample"]
    sample = SampleEntry(
        dataset=str(sample_dict["dataset"]),
        video=str(sample_dict["video"]),
        exp_id=str(sample_dict["exp_id"]),
        sentence=str(sample_dict["sentence"]),
        frame_dir=Path(sample_dict["frame_dir"]),
        frame_names=list(sample_dict["frame_names"]),
        anno_ids=list(sample_dict["anno_ids"]) if sample_dict.get("anno_ids") else None,
    )
    clip_indices = [int(i) for i in payload["clip_indices"]]
    clip_masks = np.load(Path(payload["clip_mask_path"]))

    mask_array = normalize_masks_array(clip_masks)
    if mask_array is None:
        raise RuntimeError("clip masks are invalid")

    _resize = ctx.get("resize_long_edge")
    frames = _load_sample_frames(sample, int(_resize) if _resize else None)
    predictor = build_sam2_video_predictor(
        config_file=str(ctx["sam2_config"]),
        ckpt_path=str(ctx["sam2_checkpoint"]),
        device=str(ctx["device"]),
        apply_postprocessing=bool(ctx["apply_postprocessing"]),
    )
    target_img_size = getattr(predictor, "image_size", None)
    temp_dir = dump_frames_to_tempdir(frames, target_size=target_img_size)

    try:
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
            raise RuntimeError("No valid condition frames for SAM2")

        tracked = np.zeros((len(frames), frame_height, frame_width), dtype=np.uint8)

        def ingest(iterator):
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

        full_masks = normalize_masks_array(tracked)
        if full_masks is None:
            raise RuntimeError("SAM2 propagation returned invalid masks")

        np.save(Path(payload["out_path"]), full_masks)
        return {"status": "ok"}
    finally:
        _shutil.rmtree(temp_dir, ignore_errors=True)


def _sam2_worker_count(job_count: int) -> int:
    if job_count < 1:
        return 0
    try:
        import torch as _torch
        from coast.env.gpu_monitor import SAM2_MODEL_BYTES, get_gpu_free_memory

        _num_gpus = _torch.cuda.device_count()
        free_bytes = get_gpu_free_memory()
        # Conservative: SAM2 model (~6GB) + ~2GB per video for frames/activations
        per_worker_bytes = SAM2_MODEL_BYTES + 2 * 1024**3
        available = int(free_bytes * 0.8)
        # Allow multiple workers per GPU when memory permits.
        # Each worker loads its own SAM2 model, but GPU memory sharing via
        # CUDA MPS allows packing several workers onto one GPU.
        workers_by_memory = max(1, available // per_worker_bytes)
        # Cap per GPU to avoid oversubscription: max 4 workers per GPU
        max_per_gpu = 4
        max_by_memory = min(workers_by_memory, max_per_gpu * _num_gpus)
    except Exception:
        max_by_memory = 2
    return max(1, min(job_count, max_by_memory, os.cpu_count() or 8))


_SA2VA_WORKER_CONTEXT: dict[str, object] | None = None
_STAGE2_WORKER_CONTEXT: dict[str, object] | None = None


def _init_sa2va_worker(sa2va_model_path: str, resize_long_edge: int | None = None) -> None:
    global _SA2VA_WORKER_CONTEXT
    import os as _os
    import torch as _torch

    _num_gpus = _torch.cuda.device_count()
    _needed = 10 * 1024**3  # Sa2VA model + frames ≈ 10GB
    _gpu_id = 0
    _start = _os.getpid() % _num_gpus
    for _offset in range(_num_gpus):
        _g = (_start + _offset) % _num_gpus
        _free, _ = _torch.cuda.mem_get_info(_g)
        if _free >= _needed:
            _gpu_id = _g
            break
    _torch.cuda.set_device(_gpu_id)
    _SA2VA_WORKER_CONTEXT = {
        "sa2va_model_path": sa2va_model_path,
        "gpu_id": _gpu_id,
        "resize_long_edge": resize_long_edge,
    }


def _sa2va_clip_mask_worker(payload: dict[str, object]) -> dict[str, object]:
    import torch
    from coast.datasets import SampleEntry
    from coast.segmentation.sa2va import load_sa2va_resources, build_official_refvos_prompt
    from coast.segmentation import normalize_masks_array

    ctx = _SA2VA_WORKER_CONTEXT
    if ctx is None:
        raise RuntimeError("Sa2VA worker context not initialized")

    model_path = Path(str(ctx["sa2va_model_path"]))
    resources = load_sa2va_resources(model_path)

    sample_dict = payload["sample"]
    sample = SampleEntry(
        dataset=str(sample_dict["dataset"]),
        video=str(sample_dict["video"]),
        exp_id=str(sample_dict["exp_id"]),
        sentence=str(sample_dict["sentence"]),
        frame_dir=Path(sample_dict["frame_dir"]),
        frame_names=list(sample_dict["frame_names"]),
        anno_ids=list(sample_dict["anno_ids"]) if sample_dict.get("anno_ids") else None,
    )
    clip_indices = [int(i) for i in payload["clip_indices"]]
    clip_fp = str(payload["clip_fp"])
    clip_cache_dir = Path(str(payload["clip_cache_dir"]))
    clip_mask_path = Path(str(payload["clip_mask_path"]))

    _resize = ctx.get("resize_long_edge")
    frames = _load_sample_frames(sample, int(_resize) if _resize else None)
    clip_indices = [idx for idx in clip_indices if 0 <= idx < len(frames)]
    if not clip_indices:
        raise RuntimeError("Stage1 selected no valid clip frames")
    clip_frames = [frames[idx] for idx in clip_indices]

    prompt = build_official_refvos_prompt(sample.sentence)
    try:
        with torch.inference_mode():
            result = resources.model.predict_forward(
                video=clip_frames,
                text=prompt,
                processor=resources.processor,
            )
    except Exception as exc:
        raise RuntimeError(f"Sa2VA predict_forward failed: {exc}") from exc

    masks = None
    if isinstance(result, dict) and result.get("prediction_masks"):
        masks = result["prediction_masks"][0]
    mask_array = normalize_masks_array(masks)
    if mask_array is None:
        raise RuntimeError("Sa2VA returned no valid prediction_masks")

    np.save(clip_mask_path, mask_array)
    clip_cache_dir.mkdir(parents=True, exist_ok=True)
    _write_mask_cache(
        cache_dir=clip_cache_dir,
        mask_name="clip_masks.npy",
        mask_array=mask_array,
        metadata={
            "fingerprint": clip_fp,
            "sample_key": str(payload.get("key") or ""),
            "clip_indices": clip_indices,
            "prediction_text": str(result.get("prediction") or "") if isinstance(result, dict) else "",
        },
    )
    return {
        "status": "ok",
        "prediction_text": str(result.get("prediction") or "") if isinstance(result, dict) else "",
        "clip_indices": clip_indices,
    }


def _init_stage2_backend_worker(backend_name: str, cfg_payload: dict[str, object], resize_long_edge: int | None = None) -> None:
    global _STAGE2_WORKER_CONTEXT
    import os as _os
    import torch as _torch

    _num_gpus = _torch.cuda.device_count()
    _needed = 8 * 1024**3
    _gpu_id = 0
    _start = _os.getpid() % _num_gpus
    for _offset in range(_num_gpus):
        _g = (_start + _offset) % _num_gpus
        _free, _ = _torch.cuda.mem_get_info(_g)
        if _free >= _needed:
            _gpu_id = _g
            break
    _torch.cuda.set_device(_gpu_id)
    # Map CUDA logical index → physical GPU for subprocess inheritance.
    _raw = _os.environ.get("CUDA_VISIBLE_DEVICES", "")
    _physical_gpus = [int(x.strip()) for x in _raw.split(",") if x.strip()]
    if _physical_gpus and _gpu_id < len(_physical_gpus):
        _os.environ["CUDA_VISIBLE_DEVICES"] = str(_physical_gpus[_gpu_id])
    else:
        _os.environ["CUDA_VISIBLE_DEVICES"] = str(_gpu_id)

    backend_payload = dict(cfg_payload["backend"])
    dataset_payload = dict(cfg_payload["dataset"])
    cfg_view = SimpleNamespace(
        backend=SimpleNamespace(**backend_payload),
        dataset=SimpleNamespace(**dataset_payload),
    )
    if backend_name == "lisa":
        from coast.segmentation.backends.lisa import LISASegmenter

        segmenter = LISASegmenter(cfg_view)
    elif backend_name == "referdino":
        from coast.segmentation.backends.referdino import ReferDINOSegmenter

        segmenter = ReferDINOSegmenter(cfg_view)
    else:
        raise RuntimeError(f"Unsupported stage2 backend worker: {backend_name}")
    _STAGE2_WORKER_CONTEXT = {
        "backend_name": backend_name,
        "segmenter": segmenter,
        "gpu_id": _gpu_id,
        "resize_long_edge": resize_long_edge,
    }
    atexit.register(_release_stage2_backend_worker_context)


def _release_stage2_backend_worker_context() -> None:
    global _STAGE2_WORKER_CONTEXT
    if _STAGE2_WORKER_CONTEXT is None:
        return
    _close_segmenter_runtime(_STAGE2_WORKER_CONTEXT.get("segmenter"))
    _STAGE2_WORKER_CONTEXT = None


def _stage2_backend_clip_mask_worker(payload: dict[str, object]) -> dict[str, object]:
    from coast.datasets import SampleEntry
    from coast.segmentation import normalize_masks_array

    ctx = _STAGE2_WORKER_CONTEXT
    if ctx is None:
        raise RuntimeError("Stage2 backend worker context not initialized")

    sample_dict = payload["sample"]
    sample = SampleEntry(
        dataset=str(sample_dict["dataset"]),
        video=str(sample_dict["video"]),
        exp_id=str(sample_dict["exp_id"]),
        sentence=str(sample_dict["sentence"]),
        frame_dir=Path(sample_dict["frame_dir"]),
        frame_names=list(sample_dict["frame_names"]),
        anno_ids=list(sample_dict["anno_ids"]) if sample_dict.get("anno_ids") else None,
    )
    clip_indices = [int(i) for i in payload["clip_indices"]]
    clip_fp = str(payload["clip_fp"])
    clip_cache_dir = Path(str(payload["clip_cache_dir"]))
    clip_mask_path = Path(str(payload["clip_mask_path"]))

    resize_long_edge = ctx.get("resize_long_edge")
    frames = _load_sample_frames(sample, int(resize_long_edge) if resize_long_edge else None)
    clip_indices = [idx for idx in clip_indices if 0 <= idx < len(frames)]
    if not clip_indices:
        raise RuntimeError("Stage1 selected no valid clip frames")
    clip_frames = [frames[idx] for idx in clip_indices]

    prediction = ctx["segmenter"].predict_clip_masks(clip_frames, sample.sentence)
    raw_masks = prediction.get("masks") if isinstance(prediction, dict) else prediction
    mask_array = normalize_masks_array(raw_masks)
    if mask_array is None:
        raise RuntimeError("Stage2 backend returned invalid clip masks")

    np.save(clip_mask_path, mask_array)
    clip_cache_dir.mkdir(parents=True, exist_ok=True)
    prediction_text = (
        str(prediction.get("prediction_text") or prediction.get("prediction") or "")
        if isinstance(prediction, dict)
        else ""
    )
    runtime_mode = _prediction_runtime_mode(prediction, default="")
    _write_mask_cache(
        cache_dir=clip_cache_dir,
        mask_name="clip_masks.npy",
        mask_array=mask_array,
        metadata={
            "fingerprint": clip_fp,
            "sample_key": str(payload.get("key") or ""),
            "clip_indices": clip_indices,
            "prediction_text": prediction_text,
            "runtime_mode": runtime_mode,
        },
    )
    return {
        "status": "ok",
        "prediction_text": prediction_text,
        "runtime_mode": runtime_mode,
        "clip_indices": clip_indices,
    }


def _sa2va_worker_count(job_count: int) -> int:
    if job_count < 1:
        return 0
    try:
        import torch as _torch
        from coast.env.gpu_monitor import SA2VA_MODEL_BYTES, get_gpu_free_memory

        _num_gpus = _torch.cuda.device_count()
        free_bytes = get_gpu_free_memory()
        # Conservative: Sa2VA model (~8GB) + ~1GB per video for frames/activations
        per_worker_bytes = SA2VA_MODEL_BYTES + 1 * 1024**3
        available = int(free_bytes * 0.8)
        workers_per_gpu = max(1, available // per_worker_bytes)
        max_by_memory = min(workers_per_gpu * _num_gpus, _num_gpus)
    except Exception:
        max_by_memory = 2
    return max(1, min(job_count, max_by_memory, os.cpu_count() or 4))


def _init_stage2_repair_worker(run_dir: str, gt_resources: dict[str, dict]) -> None:
    global _STAGE2_REPAIR_WORKER_CONTEXT
    _STAGE2_REPAIR_WORKER_CONTEXT = {
        "run_dir": Path(run_dir),
        "gt_resources": gt_resources,
    }


def _stage2_repair_worker(sample) -> dict[str, object]:
    context = _STAGE2_REPAIR_WORKER_CONTEXT
    if context is None:
        raise RuntimeError("Stage2 repair worker context is not initialized")
    run_dir = context["run_dir"]
    gt_resources = context["gt_resources"]
    key = sample_key(sample)
    result_path = run_dir / "artifacts" / "stage2" / sample_artifact_dir_name(key) / "result.json"
    try:
        result = StageTwoResult.from_dict(json.loads(result_path.read_text()))
        prediction_path = result.full_mask_path or result.clip_mask_path
        prediction_file = run_dir / prediction_path
        if not prediction_file.is_file():
            raise FileNotFoundError(prediction_file)
        metric = _compute_stage2_metric(sample=sample, prediction_path=prediction_file, gt_resources=gt_resources)
        if metric is None:
            return {"status": "missing_gt"}
        return {"status": "repaired", "metric": metric, "prediction_path": prediction_path}
    except Exception as exc:
        return {
            "status": "repair_failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }


def _stage2_repair_worker_count(job_count: int) -> int:
    if job_count < 1:
        return 0
    override = os.environ.get("COAST_STAGE2_REPAIR_WORKERS")
    if override:
        try:
            worker_count = int(override)
        except ValueError:
            worker_count = 0
    else:
        worker_count = min(16, os.cpu_count() or 1)
    worker_count = max(1, worker_count)
    return min(job_count, worker_count)


def _parallel_repair_result_only_samples(
    *,
    samples,
    run_dir: Path,
    state: RunState,
    metrics_path: Path,
    gt_resources: dict[str, dict],
    run_log: Path,
) -> tuple[int, int, int]:
    if not samples:
        return 0, 0, 0
    worker_count = _stage2_repair_worker_count(len(samples))
    repaired = 0
    missing_gt = 0
    repair_failed = 0
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_init_stage2_repair_worker,
        initargs=(str(run_dir), gt_resources),
    ) as pool:
        for sample, outcome in zip(samples, pool.map(_stage2_repair_worker, samples, chunksize=1)):
            key = sample_key(sample)
            status = str(outcome.get("status") or "repair_failed")
            if status == "repaired":
                metric = outcome.get("metric")
                if not isinstance(metric, dict):
                    repair_failed += 1
                    _append_run_log(
                        run_log,
                        "sample_repair_failed",
                        stage="stage2",
                        key=key,
                        error_type="RuntimeError",
                        error_message="repair worker returned invalid metric payload",
                    )
                    continue
                prediction_path = str(outcome.get("prediction_path") or "")
                prediction_file = run_dir / prediction_path
                if key not in state.metrics or not _metric_line_exists(metrics_path, key):
                    _append_metric(metrics_path, key, sample, metric, prediction_file, run_dir)
                state.record_metric(key, metric)
                repaired += 1
                _append_run_log(run_log, "sample_repaired", stage="stage2", key=key)
                continue
            if status == "missing_gt":
                state.record_skip(key, "missing_gt")
                missing_gt += 1
                _append_run_log(run_log, "sample_skipped", stage="stage2", key=key, reason="missing_gt")
                continue
            repair_failed += 1
            _append_run_log(
                run_log,
                "sample_repair_failed",
                stage="stage2",
                key=key,
                error_type=str(outcome.get("error_type") or "RuntimeError"),
                error_message=str(outcome.get("error_message") or "repair worker failed"),
            )
    return repaired, missing_gt, repair_failed


def _append_metric(metrics_path: Path, key: str, sample, metric: dict[str, float], mask_path: Path, run_dir: Path) -> None:
    payload = {
        "sample_key": key,
        "dataset": sample.dataset,
        "video": sample.video,
        "exp_id": sample.exp_id,
        "J": metric["J"],
        "F": metric["F"],
        "J&F": metric["J&F"],
        "mask_path": str(mask_path.relative_to(run_dir)),
    }
    with metrics_path.open("a") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _metric_line_exists(metrics_path: Path, key: str) -> bool:
    if not metrics_path.is_file():
        return False
    for line in metrics_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("sample_key") == key:
            return True
    return False


def build_segmenter(cfg):
    if cfg.backend.name == "sa2va":
        from coast.segmentation.sa2va import Sa2VASegmenter

        return Sa2VASegmenter(model_path=Path(cfg.backend.model_path))
    if cfg.backend.name == "lisa":
        from coast.segmentation.backends.lisa import LISASegmenter

        return LISASegmenter(cfg)
    if cfg.backend.name == "referdino":
        from coast.segmentation.backends.referdino import ReferDINOSegmenter

        return ReferDINOSegmenter(cfg)
    raise ConfigError(f"Stage2 backend is not implemented: {cfg.backend.name!r}")


def propagate_with_sam2(**kwargs):
    from coast.segmentation.sam2 import propagate_with_sam2 as _propagate_with_sam2

    return _propagate_with_sam2(**kwargs)


def _build_scorer(scoring_mode: str, scores_file: str | None, cfg=None) -> object:
    if scoring_mode == "none":
        return None
    if scoring_mode == "fake":
        return FakeScorer()
    if scoring_mode == "from-json":
        if not scores_file:
            raise ConfigError("--scores-file is required when --scoring-mode=from-json")
        return JsonScoreProvider(Path(scores_file))
    if scoring_mode == "qframe":
        if cfg is None:
            raise ConfigError("qframe scoring requires a resolved config")
        longclip_spec = cfg.models.get("longclip_l")
        checkpoint = resolve_longclip_checkpoint(longclip_spec.path if longclip_spec else None)
        scorer = QFrameScorer(
            method=cfg.method,
            longclip_root=resolve_longclip_root(None),
            checkpoint=checkpoint,
        )
        try:
            scorer.validate()
        except RuntimeError as exc:
            raise ConfigError(str(exc)) from exc
        return scorer
    if scoring_mode == "clip":
        if cfg is None:
            raise ConfigError("clip scoring requires a resolved config")
        clip_spec = cfg.models.get("clip_vit_large_patch14")
        if clip_spec is None:
            raise ConfigError("clip_vit_large_patch14 model not registered in modelscope.yaml")
        from coast.scoring.clip import CLIPScorer
        return CLIPScorer(model_path=clip_spec.path)
    if scoring_mode == "siglip":
        if cfg is None:
            raise ConfigError("siglip scoring requires a resolved config")
        siglip_spec = cfg.models.get("siglip_so400m")
        if siglip_spec is None:
            raise ConfigError("siglip_so400m model not registered in modelscope.yaml")
        from coast.scoring.siglip import SigLIPScorer
        return SigLIPScorer(model_path=siglip_spec.path)
    if scoring_mode == "blip2":
        if cfg is None:
            raise ConfigError("blip2 scoring requires a resolved config")
        blip2_spec = cfg.models.get("blip2_opt_2_7b")
        if blip2_spec is None:
            raise ConfigError("blip2_opt_2_7b model not registered in modelscope.yaml")
        from coast.scoring.blip2 import BLIP2Scorer
        return BLIP2Scorer(model_path=blip2_spec.path)
    raise ConfigError(f"Unsupported scoring mode: {scoring_mode}")


def _prediction_runtime_mode(prediction: object, default: str = "") -> str:
    if not isinstance(prediction, dict):
        return default
    value = prediction.get("runtime_mode") or prediction.get("backend_runtime_mode") or default
    return str(value or "")


def _error_type_name(exc: BaseException) -> str:
    category = getattr(exc, "category", None)
    if category:
        return str(category)
    return type(exc).__name__


def _stage2_backend_runtime_mode(cfg) -> str:
    if cfg.backend.name == "referdino":
        try:
            from coast.segmentation.backends.referdino import validate_referdino_backend

            return validate_referdino_backend(cfg).runtime.mode
        except Exception:
            return "broken"
    if cfg.backend.name == "lisa":
        return "worker" if cfg.backend.worker_enabled else "subprocess"
    if cfg.backend.name == "sa2va":
        return "builtin"
    return ""


def cmd_experiments(args: argparse.Namespace) -> int:
    """Manage the paper experiment catalog: list, show, status, run, export."""
    manifest = load_manifest()

    if args.exp_action == "list":
        experiments = list(manifest.experiments.values())
        if args.group:
            experiments = [e for e in experiments if e.group == args.group]
        if args.repo:
            experiments = [e for e in experiments if e.repo == args.repo]
        if args.status:
            experiments = [e for e in experiments if e.status == args.status]

        print(f"{'ID':<40} {'Group':<20} {'Repo':<8} {'Status':<22} {'Label'}")
        print("-" * 120)
        for spec in sorted(experiments, key=lambda e: (e.group, e.id)):
            state = check_status(spec)
            run_status = state["status"] if spec.repo == "coast" else spec.status
            print(f"{spec.id:<40} {spec.group:<20} {spec.repo:<8} {run_status:<22} {spec.label}")
        print(f"\n{len(experiments)} experiment(s)")
        return 0

    if args.exp_action == "show":
        spec = manifest.get(args.id)
        if spec is None:
            print(f"Unknown experiment: {args.id}")
            return 1
        cmd = resolve_command(spec)
        print(f"# {spec.label}")
        print(f"# Group: {spec.group}  Repo: {spec.repo}  Status: {spec.status}")
        if spec.note:
            print(f"# Note: {spec.note}")
        print(" \\\n  ".join(cmd))
        return 0

    if args.exp_action == "run":
        if args.id:
            spec = manifest.get(args.id)
            if spec is None:
                print(f"Unknown experiment: {args.id}")
                return 1
            return run_experiment(spec, dry_run=args.dry_run, max_samples=args.max_samples)

        experiments = list(manifest.experiments.values())
        if args.group:
            experiments = [e for e in experiments if e.group == args.group]
        elif args.run_all:
            if args.repo:
                experiments = [e for e in experiments if e.repo == args.repo]
            else:
                experiments = [e for e in experiments if e.repo == "coast"]
        else:
            print("Specify an experiment id, --group, or --all.")
            return 1

        experiments = [e for e in experiments if e.repo == "coast" and e.status == "runnable"]
        if not experiments:
            print("No runnable experiments found.")
            return 0

        print(f"Running {len(experiments)} experiment(s)...")
        failures: list[str] = []
        for spec in sorted(experiments, key=lambda e: (e.group, e.id)):
            print(f"\n--- {spec.id}: {spec.label} ---")
            rc = run_experiment(spec, dry_run=args.dry_run, max_samples=args.max_samples)
            if rc != 0:
                failures.append(spec.id)
                if args.stop_on_error:
                    print(f"Stopping after failure: {spec.id}")
                    break

        if failures:
            print(f"\n{len(failures)} failure(s): {', '.join(failures)}")
            return 1
        print(f"\nAll {len(experiments)} experiment(s) completed.")
        return 0

    if args.exp_action == "status":
        experiments = list(manifest.experiments.values())
        if args.group:
            experiments = [e for e in experiments if e.group == args.group]
        print(export_summary(experiments))
        return 0

    if args.exp_action == "export":
        experiments = list(manifest.experiments.values())
        if args.group:
            experiments = [e for e in experiments if e.group == args.group]

        if args.format == "summary":
            output = export_summary(experiments)
        elif args.format == "latex":
            output = export_table_sota(experiments)
        else:
            output = export_summary(experiments)

        if args.out:
            Path(args.out).write_text(output + "\n")
            print(f"Wrote {args.out}")
        else:
            print(output)
        return 0

    return 1


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run parameter sweeps from config files in configs/sweeps/."""
    import yaml

    path = Path(args.sweep)
    payload = yaml.safe_load(path.read_text()) or {}
    jobs = payload.get("jobs", [])

    if not args.execute or args.dry_run:
        print(json.dumps({"sweep": str(path), "jobs": jobs, "dry_run": bool(args.dry_run)}, indent=2, ensure_ascii=False))
        return 0

    # --execute mode: run each job sequentially via coast run
    import subprocess as sp

    print(f"Sweep: {path} ({len(jobs)} job(s))")
    failures: list[int] = []
    for i, job in enumerate(jobs, start=1):
        experiment = job.get("experiment")
        label = job.get("label", f"job_{i}")
        overrides = job.get("overrides") or {}

        cmd: list[str] = ["uv", "run", "coast", "run", "--experiment", experiment]
        cmd.extend(["--stage", "stage2", "--scoring-mode", "qframe"])
        cmd.extend(["--sam2-parallel-workers", "-1"])

        # Pass method overrides via a temporary approach: write experiment YAML with
        # method_overrides, or extend CLI to accept --method-override.
        # For now, print a note that manual override YAMLs should be used.
        if overrides:
            print(f"  [{i}/{len(jobs)}] {label}: {experiment}")
            print(f"    WARNING: overrides {overrides} require experiment preset YAMLs with method_overrides.")
            print(f"    Please use the corresponding experiment preset instead of raw overrides.")
            print(f"    Skipping job.")
            failures.append(i)
            if args.stop_on_error:
                break
            continue

        run_id = f"sweep_{path.stem}_{i}"
        cmd.extend(["--run-id", run_id])
        print(f"  [{i}/{len(jobs)}] {label}: {' '.join(cmd)}")
        rc = sp.run(cmd, check=False).returncode
        if rc != 0:
            print(f"    FAILED (exit {rc})")
            failures.append(i)
            if args.stop_on_error:
                print(f"    Stopping after failure.")
                break

    if failures:
        print(f"\n{len(failures)} job(s) failed: {failures}")
        return 1
    print(f"\nAll {len(jobs)} job(s) succeeded.")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Analyze completed runs and output aggregate metrics."""
    paths = [Path(item) for item in args.runs]
    summary = analyze_runs(paths)
    if args.out:
        write_summary(Path(args.out), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_export_keys(args: argparse.Namespace) -> int:
    """Export dataset keys to a text file."""
    data_root = os.environ.get("COAST_DATA_ROOT")
    if not data_root:
        raise ConfigError("COAST_DATA_ROOT is required for export-keys")
    samples = collect_samples(args.dataset, Path(data_root), args.split)
    if args.require_gt:
        samples = [sample for sample in samples if sample.anno_ids]
    if args.verify_mask_dict:
        gt_resources = load_gt_resources([args.dataset], Path(normalize_data_root(data_root)), args.split)
        samples = [sample for sample in samples if _sample_has_metric_gt(sample, gt_resources)]
    keys = [sample_key(sample) for sample in samples]
    if args.sort:
        keys = sorted(keys)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(keys) + ("\n" if keys else ""))
    print(json.dumps({"out": str(out_path), "count": len(samples)}, indent=2))
    return 0


def _read_keys_file(path: Path) -> list[str]:
    if not path.is_file():
        raise ConfigError(f"Selected keys file is missing: {path}")
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.strip().startswith("#")]


def _sample_has_metric_gt(sample, gt_resources: dict[str, dict]) -> bool:
    if not sample.anno_ids:
        return False
    resource = gt_resources.get(sample.dataset) or {}
    mask_dict = resource.get("mask_dict")
    if not mask_dict:
        return False
    for anno_id in sample.anno_ids:
        sequence = None
        for key in (anno_id, str(anno_id)):
            if key in mask_dict:
                sequence = mask_dict[key]
                break
        if sequence is None:
            try:
                int_id = int(anno_id)
            except (TypeError, ValueError):
                return False
            sequence = mask_dict.get(int_id)
        if not sequence or not any(sequence):
            return False
    return True


def cmd_validate_keys(args: argparse.Namespace) -> int:
    """Validate that keys exist in the dataset."""
    data_root = os.environ.get("COAST_DATA_ROOT")
    if not data_root:
        raise ConfigError("COAST_DATA_ROOT is required for validate-keys")
    samples = collect_samples(args.dataset, Path(data_root), args.split)
    samples_by_key = {sample_key(sample): sample for sample in samples}
    keys = _read_keys_file(Path(args.keys).expanduser())
    gt_resources = load_gt_resources([args.dataset], Path(normalize_data_root(data_root)), args.split)
    known = 0
    metric_ready = 0
    missing_gt = 0
    unknown_keys: list[str] = []
    missing_gt_keys: list[str] = []
    for key in keys:
        sample = samples_by_key.get(key)
        if sample is None:
            unknown_keys.append(key)
            continue
        known += 1
        if _sample_has_metric_gt(sample, gt_resources):
            metric_ready += 1
        else:
            missing_gt += 1
            missing_gt_keys.append(key)
    payload = {
        "dataset": args.dataset,
        "split": args.split,
        "keys": str(Path(args.keys).expanduser()),
        "total": len(keys),
        "known": known,
        "metric_ready": metric_ready,
        "missing_gt": missing_gt,
        "unknown": len(unknown_keys),
        "unknown_examples": unknown_keys[:10],
        "missing_gt_examples": missing_gt_keys[:10],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    """Start the COAST web UI for run observability and review."""
    import uvicorn

    uvicorn.run("coast.web.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    """COAST RefVOS experiment toolkit entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return cmd_doctor(args)
        if args.command == "run":
            return cmd_run(args)
        if args.command == "sweep":
            return cmd_sweep(args)
        if args.command == "analyze":
            return cmd_analyze(args)
        if args.command == "export-keys":
            return cmd_export_keys(args)
        if args.command == "validate-keys":
            return cmd_validate_keys(args)
        if args.command == "web":
            return cmd_web(args)
        if args.command == "experiments":
            return cmd_experiments(args)
    except ConfigError as exc:
        print(f"coast: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
