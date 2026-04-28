from __future__ import annotations

import itertools
import math
from collections.abc import Sequence


def _score_sequence(score_map: dict[int, float], total_frames: int) -> list[float]:
    return [float(score_map.get(idx, 0.0)) for idx in range(max(0, total_frames))]


def _aggregate_window_scores(scores: Sequence[float], radius: int, agg: str, kernel: str) -> list[float]:
    radius = max(0, int(radius))
    result: list[float] = []
    for center in range(len(scores)):
        start = max(0, center - radius)
        end = min(len(scores) - 1, center + radius)
        vals = [float(value) for value in scores[start : end + 1]]
        if not vals:
            result.append(0.0)
        elif agg == "max":
            result.append(max(vals))
        elif agg == "sum":
            result.append(sum(vals))
        elif kernel == "triangular":
            weights = [max(radius + 1 - abs(idx - center), 1) for idx in range(start, end + 1)]
            result.append(sum(value * weight for value, weight in zip(vals, weights)) / sum(weights))
        else:
            result.append(sum(vals) / max(1, radius * 2 + 1))
    return result


def _select_topk_centers(scores: Sequence[float], top_k: int, nms_radius: int, raw_scores: Sequence[float] | None = None) -> list[int]:
    raw_scores = raw_scores or [0.0] * len(scores)
    ordered = sorted(range(len(scores)), key=lambda idx: (-float(scores[idx]), -float(raw_scores[idx]), idx))
    selected: list[int] = []
    for idx in ordered:
        if all(abs(idx - chosen) > nms_radius for chosen in selected):
            selected.append(idx)
        if len(selected) >= top_k:
            break
    return selected


def _window(center: int, total_frames: int, radius: int) -> tuple[int, ...]:
    start = max(0, center - radius)
    end = min(total_frames - 1, center + radius)
    return tuple(range(start, end + 1))


def select_candidate_windows(
    score_maps: dict[str, dict[int, float]],
    total_frames: int,
    top_k: int,
    window_radius: int,
) -> list[tuple[int, ...]]:
    candidates: dict[tuple[int, ...], float] = {}
    for frame_scores in score_maps.values():
        ranked = sorted(frame_scores.items(), key=lambda item: (-float(item[1]), int(item[0])))[:top_k]
        for rank, (center, value) in enumerate(ranked):
            window = _window(int(center), total_frames, window_radius)
            candidates[window] = max(candidates.get(window, -math.inf), float(value) - rank * 0.01)
    return sorted(candidates, key=lambda item: candidates[item], reverse=True)


def select_candidate_windows_windowed(
    score_maps: dict[str, dict[int, float]],
    total_frames: int,
    top_k: int,
    window_radius: int,
    window_agg_radius: int | None,
    window_agg: str,
    window_kernel: str,
    window_nms_radius: int | None,
) -> list[tuple[int, ...]]:
    candidates: dict[tuple[int, ...], float] = {}
    agg_radius = window_radius if window_agg_radius is None else window_agg_radius
    nms_radius = agg_radius if window_nms_radius is None else window_nms_radius
    for frame_scores in score_maps.values():
        aggregated = _aggregate_window_scores(_score_sequence(frame_scores, total_frames), agg_radius, window_agg, window_kernel)
        raw = _score_sequence(frame_scores, total_frames)
        centers = _select_topk_centers(aggregated, top_k, nms_radius, raw)
        for rank, center in enumerate(centers):
            window = _window(center, total_frames, window_radius)
            candidates[window] = max(candidates.get(window, -math.inf), float(aggregated[center]) - rank * 0.01)
    return sorted(candidates, key=lambda item: candidates[item], reverse=True)


def build_per_clause_windows_windowed(
    *,
    score_maps: dict[str, dict[int, float]],
    total_frames: int,
    top_k: int,
    window_radius: int,
    window_agg_radius: int | None,
    window_agg: str,
    window_kernel: str,
    window_nms_radius: int | None,
    max_windows_per_clause: int | None = None,
) -> dict[str, list[tuple[int, ...]]]:
    limit = max_windows_per_clause if max_windows_per_clause and max_windows_per_clause > 0 else top_k
    agg_radius = window_radius if window_agg_radius is None else window_agg_radius
    nms_radius = agg_radius if window_nms_radius is None else window_nms_radius
    per_clause: dict[str, list[tuple[int, ...]]] = {}
    for clause, frame_scores in score_maps.items():
        raw = _score_sequence(frame_scores, total_frames)
        aggregated = _aggregate_window_scores(raw, agg_radius, window_agg, window_kernel)
        centers = _select_topk_centers(aggregated, top_k, nms_radius, raw)
        windows: list[tuple[int, ...]] = []
        for center in centers:
            candidate = _window(center, total_frames, window_radius)
            if candidate not in windows:
                windows.append(candidate)
            if len(windows) >= limit:
                break
        per_clause[clause] = windows
    return per_clause


def build_per_clause_windows(
    *,
    score_maps: dict[str, dict[int, float]],
    total_frames: int,
    top_k: int,
    window_radius: int,
    max_windows_per_clause: int | None = None,
) -> dict[str, list[tuple[int, ...]]]:
    limit = max_windows_per_clause if max_windows_per_clause and max_windows_per_clause > 0 else top_k
    per_clause: dict[str, list[tuple[int, ...]]] = {}
    for clause, frame_scores in score_maps.items():
        windows: list[tuple[int, ...]] = []
        for center, _ in sorted(frame_scores.items(), key=lambda item: (-float(item[1]), int(item[0])))[:top_k]:
            candidate = _window(int(center), total_frames, window_radius)
            if candidate not in windows:
                windows.append(candidate)
            if len(windows) >= limit:
                break
        per_clause[clause] = windows
    return per_clause


def subsample_indices(indices: Sequence[int], limit: int) -> list[int]:
    ordered = [int(idx) for idx in indices]
    if limit <= 0:
        return []
    if len(ordered) <= limit:
        return ordered
    step = (len(ordered) - 1) / max(1, limit - 1)
    return [ordered[int(round(i * step))] for i in range(limit)]


def evaluate_candidate(
    clip_indices: Sequence[int],
    sub_queries: Sequence[str],
    score_maps: dict[str, dict[int, float]],
    order_penalty_weight: float,
) -> float:
    if not clip_indices:
        return -math.inf
    coverage: list[float] = []
    positions: list[int] = []
    for sub_query in sub_queries:
        values = [float(score_maps.get(sub_query, {}).get(int(idx), 0.0)) for idx in clip_indices]
        best = max(values) if values else 0.0
        coverage.append(best)
        positions.append(values.index(best) if values else 0)
    penalty_count = 0
    pair_count = 0
    for left in range(len(positions)):
        for right in range(left + 1, len(positions)):
            pair_count += 1
            if positions[left] >= positions[right]:
                penalty_count += 1
    penalty = penalty_count / pair_count if pair_count else 0.0
    return sum(coverage) / max(1, len(coverage)) - order_penalty_weight * penalty


def evaluate_window_groups(
    *,
    per_clause_windows: dict[str, list[tuple[int, ...]]],
    sub_queries: Sequence[str],
    score_maps: dict[str, dict[int, float]],
    order_penalty_weight: float,
    max_window_groups: int | None = None,
) -> tuple[tuple[tuple[int, ...], ...] | None, list[int], float, int, int, int]:
    ordered = [per_clause_windows.get(query) or [tuple()] for query in sub_queries]
    total = math.prod(max(1, len(windows)) for windows in ordered)
    limit = max_window_groups if max_window_groups and max_window_groups > 0 else total
    best_group: tuple[tuple[int, ...], ...] | None = None
    best_union: list[int] = []
    best_score = -math.inf
    evaluated = 0
    for combo in itertools.product(*ordered):
        if evaluated >= limit:
            break
        evaluated += 1
        union_indices = sorted(set().union(*combo)) if combo else []
        score = evaluate_candidate(union_indices, sub_queries, score_maps, order_penalty_weight)
        if score > best_score:
            best_group = combo
            best_union = list(union_indices)
            best_score = score
    return best_group, best_union, best_score, total, evaluated, limit


def score_aware_sample_indices(
    union_indices: Sequence[int],
    sub_queries: Sequence[str],
    score_maps: dict[str, dict[int, float]] | None,
    clip_frame_count: int,
    *,
    min_gap: int = 0,
) -> list[int]:
    ordered = sorted({int(idx) for idx in union_indices})
    if clip_frame_count <= 0 or not ordered:
        return []
    if not score_maps:
        return subsample_indices(ordered, clip_frame_count)
    selected: list[int] = []

    def score(idx: int) -> float:
        return max(float(score_maps.get(query, {}).get(idx, 0.0)) for query in sub_queries)

    ranked = sorted(ordered, key=lambda idx: (-score(idx), idx))
    for idx in ranked:
        if score(idx) > 0 and all(abs(idx - prev) >= min_gap for prev in selected):
            selected.append(idx)
        if len(selected) >= clip_frame_count:
            return sorted(selected)
    for idx in ranked:
        if idx not in selected:
            selected.append(idx)
        if len(selected) >= clip_frame_count:
            break
    return sorted(selected)


__all__ = [
    "build_per_clause_windows",
    "build_per_clause_windows_windowed",
    "evaluate_candidate",
    "evaluate_window_groups",
    "score_aware_sample_indices",
    "select_candidate_windows",
    "select_candidate_windows_windowed",
    "subsample_indices",
]
