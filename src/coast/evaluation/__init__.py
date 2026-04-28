from __future__ import annotations

from statistics import mean


def summarize_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float | int]:
    if not metrics:
        return {"count": 0}
    return {
        "count": len(metrics),
        "J": mean(item.get("J", 0.0) for item in metrics.values()),
        "F": mean(item.get("F", 0.0) for item in metrics.values()),
        "J&F": mean(item.get("J&F", 0.0) for item in metrics.values()),
    }


def paired_delta(
    baseline: dict[str, dict[str, float]],
    candidate: dict[str, dict[str, float]],
    metric: str = "J&F",
) -> dict[str, float | int]:
    keys = sorted(set(baseline) & set(candidate))
    if not keys:
        return {"count": 0, "delta": 0.0}
    return {"count": len(keys), "delta": mean(candidate[k].get(metric, 0.0) - baseline[k].get(metric, 0.0) for k in keys)}


__all__ = ["paired_delta", "summarize_metrics"]
