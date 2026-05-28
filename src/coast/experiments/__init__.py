"""Paper experiment registry — load, query, and execute catalogued experiments.

The authoritative experiment list lives in ``configs/experiments/paper.yaml``.
This module reads that registry and maps entries to ``coast run`` invocations,
without duplicating the config resolution or pipeline orchestration logic.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentSpec:
    """A single experiment from the paper registry."""

    id: str
    label: str
    group: str
    repo: str  # "coast" | "us-tsg"
    status: str  # "runnable" | "pending_migration" | "needs_baseline"
    preset: str | None  # experiment preset path under configs/experiment/, or None
    args: dict[str, Any]  # CLI flags for `coast run`
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentSpec:
        return cls(
            id=data["id"],
            label=data.get("label", data["id"]),
            group=data.get("group", ""),
            repo=data.get("repo", "coast"),
            status=data.get("status", "runnable"),
            preset=data.get("preset"),
            args=data.get("args") or {},
            note=data.get("note", ""),
        )


@dataclass
class ExperimentGroup:
    label: str
    description: str
    table_ref: str
    experiments: list[ExperimentSpec] = field(default_factory=list)


@dataclass
class ExperimentManifest:
    """Loaded paper experiment registry."""

    experiments: dict[str, ExperimentSpec] = field(default_factory=dict)
    groups: dict[str, ExperimentGroup] = field(default_factory=dict)

    def by_group(self, group: str) -> list[ExperimentSpec]:
        return [e for e in self.experiments.values() if e.group == group]

    def by_repo(self, repo: str) -> list[ExperimentSpec]:
        return [e for e in self.experiments.values() if e.repo == repo]

    def by_status(self, status: str) -> list[ExperimentSpec]:
        return [e for e in self.experiments.values() if e.status == status]

    def get(self, experiment_id: str) -> ExperimentSpec | None:
        return self.experiments.get(experiment_id)


# ---------------------------------------------------------------------------
# Registry loading
# ---------------------------------------------------------------------------


def _registry_path(project_root: Path) -> Path:
    return project_root / "configs" / "experiments" / "paper.yaml"


def load_manifest(project_root: Path | None = None) -> ExperimentManifest:
    """Load the paper experiment registry from YAML."""
    root = (project_root or _find_project_root()).resolve()
    path = _registry_path(root)
    if not path.exists():
        raise FileNotFoundError(f"Experiment registry not found: {path}")
    payload = yaml.safe_load(path.read_text()) or {}
    manifest = ExperimentManifest()
    for entry in payload.get("experiments") or []:
        spec = ExperimentSpec.from_dict(entry)
        manifest.experiments[spec.id] = spec
    for group_name, group_data in (payload.get("groups") or {}).items():
        manifest.groups[group_name] = ExperimentGroup(
            label=group_data.get("label", group_name),
            description=group_data.get("description", ""),
            table_ref=group_data.get("table_ref", ""),
            experiments=manifest.by_group(group_name),
        )
    return manifest


def _find_project_root() -> Path:
    """Locate the COAST project root by walking upward from this file."""
    candidate = Path(__file__).resolve().parent.parent.parent.parent
    if (candidate / "pyproject.toml").exists():
        return candidate
    # Fallback: walk up from cwd
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return cwd


# ---------------------------------------------------------------------------
# Command resolution
# ---------------------------------------------------------------------------


def resolve_command(spec: ExperimentSpec) -> list[str]:
    """Convert an experiment spec into a ``coast run`` argument list.

    Returns a list suitable for ``subprocess.run``, e.g.::

        ["uv", "run", "coast", "run", "--experiment", "paper/mevis_v1_main", ...]
    """
    cmd: list[str] = ["uv", "run", "coast", "run"]

    if spec.preset:
        cmd.extend(["--experiment", spec.preset])

    args = spec.args or {}
    if args.get("stage"):
        cmd.extend(["--stage", args["stage"]])
    if args.get("scoring_mode"):
        cmd.extend(["--scoring-mode", args["scoring_mode"]])
    if args.get("sam2_parallel_workers") is not None:
        cmd.extend(["--sam2-parallel-workers", str(args["sam2_parallel_workers"])])
    if args.get("sa2va_parallel_workers") is not None:
        cmd.extend(["--sa2va-parallel-workers", str(args["sa2va_parallel_workers"])])
    if args.get("stage2_parallel_workers") is not None:
        cmd.extend(["--stage2-parallel-workers", str(args["stage2_parallel_workers"])])

    # Default run_id so repeated calls are idempotent
    cmd.extend(["--run-id", f"paper_{spec.id}"])

    return cmd


# ---------------------------------------------------------------------------
# Status checking
# ---------------------------------------------------------------------------


def _output_root_from_env() -> str | None:
    return os.environ.get("COAST_OUTPUT_ROOT")


def _find_run_dir(output_root: str, run_id: str) -> Path | None:
    """Search for a run directory matching the expected run_id."""
    base = Path(output_root)
    if not base.exists():
        return None
    # Runs are stored as runs/<experiment>/<run_id>
    for experiment_dir in base.glob("runs/**/"):
        candidate = experiment_dir / run_id
        if candidate.is_dir():
            return candidate
    # Also try direct match in case output_layout differs
    for run_dir in base.glob(f"**/{run_id}"):
        if run_dir.is_dir():
            return run_dir
    return None


def check_status(spec: ExperimentSpec) -> dict[str, Any]:
    """Check whether an experiment has been run and return its status.

    Returns a dict with:
        run: True if a run directory exists
        run_id: the expected run_id
        run_dir: path to run directory (if found)
        metrics: dict with J, F, J&F (if summary.json exists)
        status: "complete" | "running" | "failed" | "not_run"
    """
    run_id = f"paper_{spec.id}"
    result: dict[str, Any] = {"run": False, "run_id": run_id, "run_dir": None, "metrics": None, "status": "not_run"}

    output_root = _output_root_from_env()
    if not output_root:
        result["status"] = "no_output_root"
        return result

    run_dir = _find_run_dir(output_root, run_id)
    if not run_dir:
        return result

    result["run"] = True
    result["run_dir"] = str(run_dir)

    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        result["status"] = "running"
        return result

    try:
        summary = json.loads(summary_path.read_text())
    except (json.JSONDecodeError, OSError):
        result["status"] = "corrupt"
        return result

    result["metrics"] = {
        "J": summary.get("J_mean"),
        "F": summary.get("F_mean"),
        "J_F": summary.get("JF_mean"),
        "n": summary.get("n_evaluated", summary.get("n_samples")),
    }

    phase = summary.get("phase", summary.get("stage2_phase", ""))
    if phase == "complete" or summary.get("status") == "complete":
        result["status"] = "complete"
    elif summary.get("failed_count", summary.get("n_failed", 0)) > 0:
        result["status"] = "failed"
    else:
        result["status"] = "incomplete"

    return result


def run_experiment(
    spec: ExperimentSpec,
    *,
    dry_run: bool = False,
    max_samples: int | None = None,
) -> int:
    """Execute an experiment via subprocess.

    Returns the exit code.
    """
    if spec.repo != "coast":
        print(f"Experiment '{spec.id}' is marked repo={spec.repo}, status={spec.status} — skipping.")
        print(f"  Note: {spec.note}")
        return 1

    if spec.status not in ("runnable",):
        print(f"Experiment '{spec.id}' is not runnable (status={spec.status}).")
        print(f"  Note: {spec.note}")
        return 1

    cmd = resolve_command(spec)
    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])
    if dry_run:
        cmd.append("--dry-run")

    print(f"[coast experiments] Running: {' '.join(cmd)}")
    if dry_run:
        return 0

    return subprocess.run(cmd, check=False).returncode


# ---------------------------------------------------------------------------
# LaTeX export helpers
# ---------------------------------------------------------------------------


def _format_metric(value: Any) -> str:
    """Format a metric value for LaTeX."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def export_table_sota(experiments: list[ExperimentSpec]) -> str:
    """Generate a LaTeX table fragment for the SOTA comparison."""
    lines: list[str] = []
    lines.append("% Auto-generated by `coast experiments export --group sota`")
    lines.append(r"\begin{tabular}{l ccc}")
    lines.append(r"\toprule")
    lines.append(r"Experiment & $\mathcal{J}\&\mathcal{F}$ & $\mathcal{J}$ & $\mathcal{F}$ \\")
    lines.append(r"\midrule")
    for spec in experiments:
        if spec.repo != "coast" or spec.status != "runnable":
            continue
        st = check_status(spec)
        label = spec.label.split("(")[0].strip()
        if st.get("metrics"):
            m = st["metrics"]
            lines.append(f"  {label} & {_format_metric(m['J_F'])} & {_format_metric(m['J'])} & {_format_metric(m['F'])} \\\\")
        else:
            lines.append(f"  {label} & -- & -- & -- \\\\ % {st.get('status', 'not_run')}")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def export_summary(experiments: list[ExperimentSpec]) -> str:
    """Generate a plain-text summary of experiment status."""
    lines: list[str] = []
    lines.append(f"{'ID':<40} {'Group':<20} {'Repo':<8} {'Status':<20} {'J&F':>8}")
    lines.append("-" * 100)
    for spec in experiments:
        st = check_status(spec)
        jf = f"{st['metrics']['J_F']:.1f}" if st.get("metrics") and st["metrics"].get("J_F") else "-"
        lines.append(f"{spec.id:<40} {spec.group:<20} {spec.repo:<8} {st['status']:<20} {jf:>8}")
    return "\n".join(lines)


__all__ = [
    "ExperimentSpec",
    "ExperimentGroup",
    "ExperimentManifest",
    "check_status",
    "export_summary",
    "export_table_sota",
    "load_manifest",
    "resolve_command",
    "run_experiment",
]
