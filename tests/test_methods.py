from __future__ import annotations

from coast.methods import score_aware_sample_indices, select_window_centers


def test_window_topk_aggregates_scores_and_applies_nms() -> None:
    centers = select_window_centers(
        scores=[0.0, 0.2, 0.8, 0.7, 0.1, 0.9, 0.85],
        top_k=2,
        radius=1,
        mode="window_topk",
        agg="mean",
        nms_radius=2,
    )

    assert centers == [5, 2]


def test_score_aware_sampling_keeps_min_gap_and_budget() -> None:
    indices = score_aware_sample_indices(
        candidate_indices=[0, 1, 2, 3, 4, 5],
        scores=[0.2, 0.9, 0.8, 0.7, 0.6, 0.1],
        budget=3,
        min_gap=2,
    )

    assert indices == [1, 3, 5]
