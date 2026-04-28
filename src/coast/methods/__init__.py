from __future__ import annotations

from collections.abc import Sequence


def select_window_centers(
    scores: Sequence[float],
    *,
    top_k: int,
    radius: int,
    mode: str,
    agg: str = "mean",
    nms_radius: int | None = None,
) -> list[int]:
    if mode not in {"frame_topk", "window_topk"}:
        raise ValueError(f"Unsupported window selection mode: {mode}")
    if not scores or top_k <= 0:
        return []
    nms = radius if nms_radius is None else nms_radius
    ranked: list[tuple[float, int]] = []
    for idx, score in enumerate(scores):
        if mode == "frame_topk":
            value = float(score)
        else:
            left = max(0, idx - radius)
            right = min(len(scores), idx + radius + 1)
            window = [float(x) for x in scores[left:right]]
            if agg == "sum":
                value = sum(window)
            elif agg == "max":
                value = max(window)
            elif agg == "mean":
                # Use the full theoretical window width so edge centers do not
                # get inflated by shorter partial windows.
                value = sum(window) / max(1, radius * 2 + 1)
            else:
                raise ValueError(f"Unsupported aggregation: {agg}")
        ranked.append((value, idx))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    selected: list[int] = []
    for _, idx in ranked:
        if all(abs(idx - prev) > nms for prev in selected):
            selected.append(idx)
        if len(selected) == top_k:
            break
    return selected


def score_aware_sample_indices(
    *,
    candidate_indices: Sequence[int],
    scores: Sequence[float],
    budget: int,
    min_gap: int,
) -> list[int]:
    if budget <= 0:
        return []
    score_by_index = {int(idx): float(scores[int(idx)]) for idx in candidate_indices if 0 <= int(idx) < len(scores)}
    ranked = sorted(score_by_index, key=lambda idx: (-score_by_index[idx], idx))
    selected: list[int] = []
    for idx in ranked:
        if all(abs(idx - prev) >= min_gap for prev in selected):
            selected.append(idx)
        if len(selected) == budget:
            break
    if len(selected) < budget:
        for idx in sorted(score_by_index):
            if idx not in selected:
                selected.append(idx)
            if len(selected) == budget:
                break
    return sorted(selected)


def uniform_sample_indices(candidate_indices: Sequence[int], budget: int) -> list[int]:
    if budget <= 0 or not candidate_indices:
        return []
    if budget >= len(candidate_indices):
        return [int(x) for x in candidate_indices]
    step = (len(candidate_indices) - 1) / max(1, budget - 1)
    return [int(candidate_indices[round(i * step)]) for i in range(budget)]


__all__ = ["score_aware_sample_indices", "select_window_centers", "uniform_sample_indices"]
