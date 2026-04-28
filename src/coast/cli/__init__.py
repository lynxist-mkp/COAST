from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path
from time import strftime

from coast.config import ConfigError, load_resolved_config, normalize_data_root, write_resolved_config
from coast.datasets import check_dataset_assets, collect_samples, sample_key
from coast.env.gpu import check_gpu_runtime
from coast.methods.stage1 import artifact_name, run_stage1
from coast.models import validate_model_registry
from coast.reports import analyze_runs, write_summary
from coast.scoring import FakeScorer, JsonScoreProvider
from coast.scoring.qframe import QFrameScorer, resolve_longclip_checkpoint, resolve_longclip_root, validate_longclip_repo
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
    run.add_argument("--stage", choices=["init", "stage1"], default=None, help="Execution stage.")
    run.add_argument("--scoring-mode", choices=["fake", "from-json", "qframe"], default=None)
    run.add_argument("--scores-file", default=None, help="JSON scores file for --scoring-mode from-json.")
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
    scorer = _build_scorer(scoring_mode, scores_file, cfg) if stage == "stage1" else None
    run_id = args.run_id or strftime("%Y%m%d_%H%M%S")
    exp_name = cfg.experiment.replace("/", "_")
    run_dir = Path(cfg.paths.output_root) / exp_name / run_id
    write_resolved_config(cfg, run_dir / "config.resolved.yaml")
    samples = collect_samples(cfg.dataset.name, Path(cfg.paths.data_root), cfg.dataset.split)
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
        completed = 0
        failed = 0
        selected_lengths: list[int] = []
        artifact_dir = run_dir / "artifacts" / "stage1"
        for sample in samples:
            key = sample_key(sample)
            try:
                result = run_stage1(sample, method=cfg.method, scorer=scorer)
                result.write_json(artifact_dir / artifact_name(key))
                state.record_completed(key)
                completed += 1
                selected_lengths.append(len(result.selected_clip_indices))
            except Exception as exc:
                state.record_skip(key, f"stage1_failed:{type(exc).__name__}:{exc}")
                failed += 1
        state.save()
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
    print(json.dumps({"run_dir": str(run_dir), "selected": len(selected), "status": "initialized"}, indent=2))
    return 0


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
