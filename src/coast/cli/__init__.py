from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path
from time import strftime

import numpy as np

from coast.config import ConfigError, load_resolved_config, normalize_data_root, write_resolved_config
from coast.datasets import check_dataset_assets, collect_samples, filter_samples, sample_key
from coast.env.gpu import check_gpu_runtime
from coast.evaluation import build_ground_truth, compute_sample_metrics, load_gt_resources, resize_volume_nearest
from coast.evaluation import summarize_metrics as summarize_metric_values
from coast.methods.stage1 import StageOneResult, artifact_name, run_stage1
from coast.models import validate_model_registry
from coast.reports import analyze_runs, write_summary
from coast.scoring import FakeScorer, JsonScoreProvider
from coast.scoring.qframe import QFrameScorer, resolve_longclip_checkpoint, resolve_longclip_root, validate_longclip_repo
from coast.segmentation import StageTwoResult, normalize_masks_array, sample_artifact_dir_name
from coast.tracking import RunState


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="coast", description="COAST RefVOS experiment CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Check runtime, CUDA, and path readiness.")
    doctor.add_argument("--mock", action="store_true", help="Run CPU-safe mock checks for CI.")
    doctor.add_argument("--strict-gpu", action="store_true", help="Require the full GPU runtime stack.")

    run = sub.add_parser("run", help="Resolve and run an experiment.")
    run.add_argument("--experiment", default=None, help="Experiment preset, e.g. paper/mevis_v1_main.")
    run.add_argument("--method", default=None, help="Method preset name.")
    run.add_argument("--dataset", default=None, help="Dataset preset name.")
    run.add_argument("--split", default=None, help="Dataset split or alias.")
    run.add_argument("--backend", default=None, help="Backend preset name.")
    run.add_argument("--run-id", default=None, help="Run id. Defaults to a timestamp.")
    run.add_argument("--stage", choices=["init", "stage1", "stage2"], default=None, help="Execution stage.")
    run.add_argument("--scoring-mode", choices=["fake", "from-json", "qframe"], default=None)
    run.add_argument("--scores-file", default=None, help="JSON scores file for --scoring-mode from-json.")
    run.add_argument("--max-samples", type=int, default=None, help="Deterministically limit selected samples.")
    run.add_argument("--ignore-missing-keys", action="store_true", help="Allow paper presets to run without their keys file.")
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

    return parser


def cmd_doctor(args: argparse.Namespace) -> int:
    print("COAST doctor")
    print(f"python: {platform.python_version()}")
    if args.mock:
        print("mock: ok")
        return 0
    try:
        cfg = load_resolved_config(project_root=Path.cwd())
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
        try:
            from coast.segmentation.sa2va import validate_sa2va_model_path

            validate_sa2va_model_path(Path(cfg.backend.model_path))
            print(f"stage2: sa2va: ok ({cfg.backend.model_path})")
        except Exception as exc:
            print(f"stage2: sa2va: missing ({cfg.backend.model_path}) {exc}")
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
    if runtime_overrides:
        cfg = replace(cfg, runtime=replace(cfg.runtime, **runtime_overrides))
    if args.dry_run:
        print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
        return 0
    stage = cfg.runtime.stage
    scoring_mode = cfg.runtime.scoring_mode
    scores_file = cfg.runtime.scores_file
    scorer = _build_scorer(scoring_mode, scores_file, cfg) if stage in {"stage1", "stage2"} else None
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
    (run_dir / "logs" / "run.log").write_text("COAST run initialized\n")
    state = RunState(run_dir / "state.json", selected=selected)
    if cfg.runtime.resume and (run_dir / "state.json").exists():
        existing = RunState.load(run_dir / "state.json")
        if existing.selected == selected:
            state = existing
    state.save()
    if stage == "stage1":
        completed, failed, selected_lengths = _run_stage1_samples(
            samples=samples,
            artifact_dir=run_dir / "artifacts" / "stage1",
            state=state,
            cfg=cfg,
            scorer=scorer,
            reuse_existing=False,
        )
        summary = {
            "count": len(selected),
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
        segmenter = build_segmenter(cfg)
        gt_resources = (
            load_gt_resources([cfg.dataset.name], Path(cfg.paths.data_root), cfg.dataset.split)
            if cfg.runtime.eval_metrics
            else {}
        )
        stage1_completed, stage1_failed, stage2_completed, stage2_failed, missing_gt = _run_stage2_samples(
            samples=samples,
            run_dir=run_dir,
            stage1_artifact_dir=run_dir / "artifacts" / "stage1",
            stage2_artifact_dir=run_dir / "artifacts" / "stage2",
            metrics_path=run_dir / "metrics.jsonl",
            state=state,
            cfg=cfg,
            scorer=scorer,
            segmenter=segmenter,
            gt_resources=gt_resources,
        )
        state.save()
        metrics_summary = summarize_metric_values(state.metrics)
        summary = {
            "count": len(selected),
            "stage": "stage2",
            "stage1_completed": stage1_completed,
            "stage1_failed": stage1_failed,
            "stage2_completed": stage2_completed,
            "stage2_failed": stage2_failed,
            "stage2_backend": cfg.backend.name,
            "sam2_enabled": bool(cfg.backend.sam2.enabled),
            "metrics_count": metrics_summary.get("count", 0),
            "missing_gt": missing_gt,
            "method": cfg.method.name,
            "scoring_mode": scoring_mode,
        }
        for metric_name in ("J", "F", "J&F"):
            if metric_name in metrics_summary:
                summary[metric_name] = metrics_summary[metric_name]
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps({"run_dir": str(run_dir), **summary}, indent=2, ensure_ascii=False))
        return 1 if stage1_failed or stage2_failed else 0
    print(json.dumps({"run_dir": str(run_dir), "selected": len(selected), "status": "initialized"}, indent=2))
    return 0


def _resolve_keys_file(keys_file: str | None, project_root: Path, *, ignore_missing: bool = False) -> str | None:
    if not keys_file:
        return None
    path = Path(keys_file).expanduser()
    resolved = path if path.is_absolute() else project_root / path
    if resolved.is_file():
        return str(resolved)
    if ignore_missing:
        return None
    raise ConfigError(f"Selected keys file is missing: {resolved}")


def _run_stage1_samples(
    *,
    samples,
    artifact_dir: Path,
    state: RunState,
    cfg,
    scorer: object,
    reuse_existing: bool,
) -> tuple[int, int, list[int]]:
    completed = 0
    failed = 0
    selected_lengths: list[int] = []
    for sample in samples:
        key = sample_key(sample)
        artifact_path = artifact_dir / artifact_name(key)
        try:
            if reuse_existing and artifact_path.is_file():
                result = StageOneResult.from_dict(json.loads(artifact_path.read_text()))
            else:
                result = run_stage1(sample, method=cfg.method, scorer=scorer)
                result.write_json(artifact_path)
            state.record_completed(key)
            completed += 1
            selected_lengths.append(len(result.selected_clip_indices))
        except Exception as exc:
            state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
            failed += 1
    state.save()
    return completed, failed, selected_lengths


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


def _load_sample_frames(sample) -> list[object]:
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - optional GPU/runtime dependency
        raise ConfigError("Stage2 requires pillow/PIL. Run `scripts/env/sync_gpu.sh`.") from exc
    frames = []
    for idx in range(len(sample.frame_names)):
        with Image.open(_resolve_frame_path(sample, idx)) as image:
            frames.append(image.convert("RGB"))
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
    segmenter,
    gt_resources: dict[str, dict],
) -> tuple[int, int, int, int, int]:
    stage1_completed = 0
    stage1_failed = 0
    stage2_completed = 0
    stage2_failed = 0
    missing_gt = 0
    for sample in samples:
        key = sample_key(sample)
        sample_dir = stage2_artifact_dir / sample_artifact_dir_name(key)
        result_path = sample_dir / "result.json"
        if cfg.runtime.resume and result_path.is_file():
            state.record_completed(key)
            stage1_completed += 1
            stage2_completed += 1
            if cfg.runtime.eval_metrics and key in state.skips and state.skips[key] == "missing_gt":
                missing_gt += 1
            continue
        try:
            stage1_artifact = stage1_artifact_dir / artifact_name(key)
            if stage1_artifact.is_file():
                stage1_result = StageOneResult.from_dict(json.loads(stage1_artifact.read_text()))
            else:
                stage1_result = run_stage1(sample, method=cfg.method, scorer=scorer)
                stage1_result.write_json(stage1_artifact)
        except Exception as exc:
            state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
            stage1_failed += 1
            stage2_failed += 1
            continue
        stage1_completed += 1
        try:
            frames = _load_sample_frames(sample)
            clip_indices = [idx for idx in stage1_result.selected_clip_indices if 0 <= idx < len(frames)]
            if not clip_indices:
                raise RuntimeError("Stage1 selected no valid clip frames")
            clip_frames = [frames[idx] for idx in clip_indices]
            prediction = segmenter.predict_clip_masks(clip_frames, sample.sentence)
            raw_masks = prediction.get("masks") if isinstance(prediction, dict) else prediction
            clip_masks = normalize_masks_array(raw_masks)
            if clip_masks is None:
                raise RuntimeError("Stage2 backend returned invalid clip masks")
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
                else:
                    if key not in state.metrics:
                        _append_metric(metrics_path, key, sample, metric, full_mask_path or clip_mask_path, run_dir)
                    state.record_metric(key, metric)
        except Exception as exc:
            state.record_skip(key, f"stage2_failed:{type(exc).__name__}:{exc}")
            stage2_failed += 1
    return stage1_completed, stage1_failed, stage2_completed, stage2_failed, missing_gt


def _compute_stage2_metric(*, sample, prediction_path: Path, gt_resources: dict[str, dict]) -> dict[str, float] | None:
    gt = build_ground_truth(sample, gt_resources.get(sample.dataset))
    if gt is None:
        return None
    pred = np.load(prediction_path)
    pred = resize_volume_nearest(pred, int(gt.shape[1]), int(gt.shape[2]))
    if pred.shape[0] != gt.shape[0]:
        return None
    return compute_sample_metrics(gt, pred)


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


def build_segmenter(cfg):
    if cfg.backend.name != "sa2va":
        raise ConfigError(f"Stage2 currently supports only backend=sa2va, got {cfg.backend.name!r}")
    from coast.segmentation.sa2va import Sa2VASegmenter

    return Sa2VASegmenter(model_path=Path(cfg.backend.model_path))


def propagate_with_sam2(**kwargs):
    from coast.segmentation.sam2 import propagate_with_sam2 as _propagate_with_sam2

    return _propagate_with_sam2(**kwargs)


def _build_scorer(scoring_mode: str, scores_file: str | None, cfg=None) -> object:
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
    raise ConfigError(f"Unsupported scoring mode: {scoring_mode}")


def cmd_sweep(args: argparse.Namespace) -> int:
    import yaml

    path = Path(args.sweep)
    payload = yaml.safe_load(path.read_text()) or {}
    jobs = payload.get("jobs", [])
    print(json.dumps({"sweep": str(path), "jobs": jobs, "dry_run": bool(args.dry_run)}, indent=2, ensure_ascii=False))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    paths = [Path(item) for item in args.runs]
    summary = analyze_runs(paths)
    if args.out:
        write_summary(Path(args.out), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_export_keys(args: argparse.Namespace) -> int:
    data_root = os.environ.get("COAST_DATA_ROOT")
    if not data_root:
        raise ConfigError("COAST_DATA_ROOT is required for export-keys")
    samples = collect_samples(args.dataset, Path(data_root), args.split)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sample_key(sample) for sample in samples) + "\n")
    print(json.dumps({"out": str(out_path), "count": len(samples)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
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
    except ConfigError as exc:
        print(f"coast: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
