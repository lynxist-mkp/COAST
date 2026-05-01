from __future__ import annotations

import pytest

from coast.env.gpu_monitor import (
    compute_safe_batch_size,
    estimate_per_sample_memory,
)


def test_estimate_per_sample_memory_scales_with_frame_count() -> None:
    small = estimate_per_sample_memory(frame_count=10, clause_count=2)
    large = estimate_per_sample_memory(frame_count=60, clause_count=2)
    assert large > small
    assert small > 0


def test_estimate_per_sample_memory_scales_with_clause_count() -> None:
    small = estimate_per_sample_memory(frame_count=30, clause_count=1)
    large = estimate_per_sample_memory(frame_count=30, clause_count=6)
    assert large >= small


def test_estimate_per_sample_memory_mosaic_increases_cost() -> None:
    base = estimate_per_sample_memory(frame_count=10, clause_count=2, mosaic_size=1)
    mosaic = estimate_per_sample_memory(frame_count=10, clause_count=2, mosaic_size=3)
    assert mosaic >= base


class TestComputeSafeBatchSize:
    def test_all_fit(self) -> None:
        # 25 GB free, 4 GB model, 0.8 factor => 16.8 GB available
        # 10 samples × 1 GB = 10 GB → all 10 fit
        costs = [1024**3] * 10
        free = 25 * 1024**3
        model = 4 * 1024**3
        assert compute_safe_batch_size(costs, free, model, safety_factor=0.8) == 10

    def test_partial_fit(self) -> None:
        # 25 GB free, 4 GB model, 0.8 factor => 16.8 GB available
        # 10 samples × 2 GB = 20 GB → 8 fit
        costs = [2 * 1024**3] * 10
        free = 25 * 1024**3
        model = 4 * 1024**3
        assert compute_safe_batch_size(costs, free, model, safety_factor=0.8) == 8

    def test_clamps_to_one(self) -> None:
        # Very tight memory – should never return 0
        costs = [10 * 1024**3]
        free = 5 * 1024**3
        model = 4 * 1024**3
        assert compute_safe_batch_size(costs, free, model, safety_factor=0.8) == 1

    def test_empty_costs_returns_one(self) -> None:
        assert compute_safe_batch_size([], 25 * 1024**3, 4 * 1024**3, 0.8) == 1

    def test_no_available_returns_one(self) -> None:
        costs = [1024**3] * 5
        free = 3 * 1024**3
        model = 4 * 1024**3
        assert compute_safe_batch_size(costs, free, model, safety_factor=0.8) == 1

    def test_honors_safety_factor(self) -> None:
        costs = [1024**3] * 10
        free = 15 * 1024**3  # 15 - 4 = 11 GB available
        model = 4 * 1024**3
        # safety=0.8 → 8.8 GB → 8 fit
        assert compute_safe_batch_size(costs, free, model, safety_factor=0.8) == 8
        # safety=1.0 → 11 GB → 10 fit (capped at len)
        assert compute_safe_batch_size(costs, free, model, safety_factor=1.0) == 10
