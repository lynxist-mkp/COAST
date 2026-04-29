from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from coast.config import MethodConfig
from coast.datasets import SampleEntry, sample_key
from coast.methods.chunking import chunk_expression
from coast.methods.mosaic import select_sampled_positions
from coast.methods.windows import (
    build_per_clause_windows,
    build_per_clause_windows_windowed,
    evaluate_candidate,
    evaluate_window_groups,
    score_aware_sample_indices,
    select_candidate_windows,
    select_candidate_windows_windowed,
    subsample_indices,
)


@dataclass(frozen=True)
class StageOneResult:
    sample_key: str
    clauses: list[str]
    frame_indices: list[int]
    scores: dict[str, dict[int, float]]
    candidate_windows: list[list[int]]
    selected_clip_indices: list[int]
    method_config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_key": self.sample_key,
            "clauses": self.clauses,
            "frame_indices": self.frame_indices,
            "scores": {
                clause: {str(idx): value for idx, value in frame_scores.items()}
                for clause, frame_scores in self.scores.items()
            },
            "candidate_windows": self.candidate_windows,
            "selected_clip_indices": self.selected_clip_indices,
            "method_config": self.method_config,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StageOneResult":
        return cls(
            sample_key=str(payload["sample_key"]),
            clauses=[str(item) for item in payload.get("clauses", [])],
            frame_indices=[int(item) for item in payload.get("frame_indices", [])],
            scores={
                str(clause): {int(idx): float(value) for idx, value in frame_scores.items()}
                for clause, frame_scores in (payload.get("scores") or {}).items()
            },
            candidate_windows=[[int(idx) for idx in window] for window in payload.get("candidate_windows", [])],
            selected_clip_indices=[int(idx) for idx in payload.get("selected_clip_indices", [])],
            method_config=dict(payload.get("method_config") or {}),
        )

    def write_json(self, path: Path) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))


def _score_sample(
    scorer: object,
    *,
    sample: SampleEntry,
    clauses: list[str],
    frame_indices: list[int],
) -> dict[str, dict[int, float]]:
    frame_count = len(sample.frame_names)
    if hasattr(scorer, "score_sample_entry"):
        return scorer.score_sample_entry(
            sample=sample,
            clauses=clauses,
            frame_indices=frame_indices,
        )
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


def _candidate_windows(
    *,
    score_maps: dict[str, dict[int, float]],
    frame_count: int,
    method: MethodConfig,
) -> list[tuple[int, ...]]:
    if method.window_select == "window_topk":
        return select_candidate_windows_windowed(
            score_maps,
            total_frames=frame_count,
            top_k=method.top_k_windows,
            window_radius=method.window_radius,
            window_agg_radius=method.window_agg_radius,
            window_agg=method.window_agg,
            window_kernel=method.window_kernel,
            window_nms_radius=method.window_nms_radius,
        )
    return select_candidate_windows(
        score_maps,
        total_frames=frame_count,
        top_k=method.top_k_windows,
        window_radius=method.window_radius,
    )


def _select_clip_indices(
    *,
    score_maps: dict[str, dict[int, float]],
    clauses: list[str],
    candidate_windows: list[tuple[int, ...]],
    frame_count: int,
    method: MethodConfig,
) -> list[int]:
    if not candidate_windows:
        candidate_windows = [tuple(range(frame_count))]
    best_union: list[int] = list(candidate_windows[0])
    best_group: tuple[tuple[int, ...], ...] | None = None
    if method.multi_window_group:
        if method.window_select == "window_topk":
            per_clause = build_per_clause_windows_windowed(
                score_maps=score_maps,
                total_frames=frame_count,
                top_k=method.top_k_windows,
                window_radius=method.window_radius,
                window_agg_radius=method.window_agg_radius,
                window_agg=method.window_agg,
                window_kernel=method.window_kernel,
                window_nms_radius=method.window_nms_radius,
                max_windows_per_clause=method.max_windows_per_clause,
            )
        else:
            per_clause = build_per_clause_windows(
                score_maps=score_maps,
                total_frames=frame_count,
                top_k=method.top_k_windows,
                window_radius=method.window_radius,
                max_windows_per_clause=method.max_windows_per_clause,
            )
        best_group, best_union, _, _, _, _ = evaluate_window_groups(
            per_clause_windows=per_clause,
            sub_queries=clauses,
            score_maps=score_maps,
            order_penalty_weight=method.order_penalty,
            max_window_groups=method.max_window_groups,
        )
    else:
        best_score = float("-inf")
        for window in candidate_windows[: method.max_windows_to_eval]:
            score = evaluate_candidate(window, clauses, score_maps, method.order_penalty)
            if score > best_score:
                best_score = score
                best_union = list(window)
    if method.clip_sampling == "score":
        del best_group
        return score_aware_sample_indices(
            best_union,
            clauses,
            score_maps,
            method.clip_frame_count,
            min_gap=method.clip_sampling_min_gap,
        )
    return subsample_indices(sorted(best_union), method.clip_frame_count)


def run_stage1(sample: SampleEntry, *, method: MethodConfig, scorer: object) -> StageOneResult:
    clauses = chunk_expression(sample.sentence, force_single_clause=method.force_single_clause)
    frame_count = len(sample.frame_names)
    frame_indices = select_sampled_positions(frame_count, method.tsg_stride, method.tsg_max_samples)
    score_maps = _score_sample(scorer, sample=sample, clauses=clauses, frame_indices=frame_indices)
    return build_stage1_from_scores(
        sample=sample,
        method=method,
        clauses=clauses,
        frame_indices=frame_indices,
        score_maps=score_maps,
    )


def build_stage1_from_scores(
    *,
    sample: SampleEntry,
    method: MethodConfig,
    clauses: list[str],
    frame_indices: list[int],
    score_maps: dict[str, dict[int, float]],
) -> StageOneResult:
    frame_count = len(sample.frame_names)
    windows = _candidate_windows(score_maps=score_maps, frame_count=frame_count, method=method)
    selected = _select_clip_indices(
        score_maps=score_maps,
        clauses=clauses,
        candidate_windows=windows,
        frame_count=frame_count,
        method=method,
    )
    return StageOneResult(
        sample_key=sample_key(sample),
        clauses=clauses,
        frame_indices=frame_indices,
        scores=score_maps,
        candidate_windows=[list(window) for window in windows],
        selected_clip_indices=selected,
        method_config=asdict(method),
    )


def artifact_name(key: str) -> str:
    return key.replace("/", "__") + ".json"


__all__ = ["StageOneResult", "artifact_name", "build_stage1_from_scores", "run_stage1"]
