from __future__ import annotations

import json
from pathlib import Path

from coast.config import MethodConfig
from coast.datasets import SampleEntry
from coast.methods.chunking import chunk_expression
from coast.methods.mosaic import build_mosaic_groups, select_sampled_positions
from coast.methods.stage1 import StageOneResult, run_stage1
from coast.methods.windows import build_per_clause_windows_windowed, evaluate_window_groups
from coast.scoring.fake import FakeScorer
from coast.scoring.from_json import JsonScoreProvider


def make_sample(frame_count: int = 8, sentence: str = "the dog jumps and then sits") -> SampleEntry:
    return SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id="0",
        sentence=sentence,
        frame_dir=Path("/tmp/frames"),
        frame_names=[f"{idx:05d}" for idx in range(frame_count)],
        anno_ids=[1],
    )


def test_rule_chunker_splits_temporal_connectors_and_respects_force_single_clause() -> None:
    assert chunk_expression("the dog jumps, then sits while looking left") == [
        "the dog jumps",
        "sits",
        "looking left",
    ]
    assert chunk_expression("the dog jumps and then sits", force_single_clause=True) == [
        "the dog jumps and then sits"
    ]


def test_mosaic_sampling_matches_stage1_stride_and_cap() -> None:
    assert select_sampled_positions(frame_count=20, stride=3, max_frames=4) == [0, 3, 9, 15]
    assert build_mosaic_groups([0, 4, 8], mosaic_size=4, mode="center", total_frames=10, mosaic_radius=2) == [
        (0, [0, 1, 1, 2]),
        (4, [2, 3, 5, 6]),
        (8, [6, 7, 8, 9]),
    ]


def test_window_group_scoring_prefers_ordered_clause_coverage() -> None:
    score_maps = {
        "jump": {1: 0.9, 6: 0.1},
        "sit": {1: 0.1, 6: 0.9},
    }
    per_clause = build_per_clause_windows_windowed(
        score_maps=score_maps,
        total_frames=8,
        top_k=2,
        window_radius=1,
        window_agg_radius=1,
        window_agg="mean",
        window_kernel="uniform",
        window_nms_radius=1,
        max_windows_per_clause=2,
    )

    group, union_indices, score, total, evaluated, limit = evaluate_window_groups(
        per_clause_windows=per_clause,
        sub_queries=["jump", "sit"],
        score_maps=score_maps,
        order_penalty_weight=0.3,
        max_window_groups=8,
    )

    assert group is not None
    assert union_indices == [0, 1, 2, 5, 6, 7]
    assert score > 0.8
    assert total == 4
    assert evaluated == 4
    assert limit == 8


def test_stage1_result_json_round_trip_and_paper_defaults_select_score_frames() -> None:
    method = MethodConfig()
    result = run_stage1(make_sample(), method=method, scorer=FakeScorer())

    assert result.sample_key == "mevis/vid1/0"
    assert result.clauses == ["the dog jumps", "sits"]
    assert result.structured_clauses == [
        {
            "id": 1,
            "clause_text": "the dog jumps",
            "target_entity": "the dog jumps",
            "motion": "",
            "context_entities": [],
            "pose_or_attributes": [],
            "expected_target_count": 1,
        },
        {
            "id": 2,
            "clause_text": "sits",
            "target_entity": "sits",
            "motion": "",
            "context_entities": [],
            "pose_or_attributes": [],
            "expected_target_count": 1,
        },
    ]
    assert result.clause_source == "rule"
    assert result.frame_indices == [0, 4]
    assert result.selected_clip_indices == [2, 3, 4, 5, 6]
    assert result.method_config["clip_sampling"] == "score"

    payload = result.to_dict()
    restored = StageOneResult.from_dict(payload)
    assert restored == result


def test_from_json_scorer_drives_deterministic_stage1_selection(tmp_path: Path) -> None:
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(
        json.dumps(
            {
                "mevis/vid1/0": {
                    "the dog": {"2": 0.9, "4": 0.8, "6": 0.7},
                }
            }
        )
    )
    method = MethodConfig(
        name="coast_paper61_7",
        force_single_clause=False,
        frame_scorer="qframe",
        qframe_interp=True,
        qframe_use_gumbel=False,
        qframe_query_aware=False,
        qframe_multi_res=False,
        tsg_stride=1,
        tsg_max_samples=8,
        tsg_mosaic_size=1,
        tsg_mosaic_mode="center",
        tsg_mosaic_radius=4,
        window_select="window_topk",
        top_k_windows=8,
        window_radius=4,
        window_agg_radius=4,
        window_agg="mean",
        window_kernel="uniform",
        window_nms_radius=4,
        multi_window_group=False,
        max_windows_per_clause=3,
        max_window_groups=64,
        clip_frame_count=3,
        clip_sampling="score",
        clip_sampling_min_gap=2,
        max_windows_to_eval=12,
        order_penalty=0.3,
        use_mllm_chunker=False,
    )

    result = run_stage1(
        make_sample(frame_count=8, sentence="the dog"),
        method=method,
        scorer=JsonScoreProvider(scores_path),
    )

    assert result.selected_clip_indices == [2, 4, 6]


def test_stage1_result_from_legacy_payload_populates_structured_clauses() -> None:
    payload = {
        "sample_key": "mevis/vid1/0",
        "clauses": ["jump", "sit"],
        "frame_indices": [0, 4],
        "scores": {"jump": {"0": 0.5}, "sit": {"4": 0.6}},
        "candidate_windows": [[0, 1, 2], [3, 4, 5]],
        "selected_clip_indices": [0, 2, 4],
        "method_config": {"clip_sampling": "score"},
    }

    result = StageOneResult.from_dict(payload)

    assert result.clause_source == "rule"
    assert [entry["clause_text"] for entry in result.structured_clauses] == ["jump", "sit"]
    assert result.clauses == ["jump", "sit"]


def test_stage1_uses_mllm_chunker_runner_when_enabled() -> None:
    result = run_stage1(
        make_sample(frame_count=8, sentence="the dog jumps and then sits"),
        method=MethodConfig(use_mllm_chunker=True),
        scorer=FakeScorer(),
        chunker_runner=lambda sample: (
            ["the dog jumps", "the dog sits"],
            [
                {
                    "id": 1,
                    "clause_text": "the dog jumps",
                    "target_entity": "the dog",
                    "motion": "jumps",
                    "context_entities": [],
                    "pose_or_attributes": [],
                    "expected_target_count": 1,
                },
                {
                    "id": 2,
                    "clause_text": "the dog sits",
                    "target_entity": "the dog",
                    "motion": "sits",
                    "context_entities": [],
                    "pose_or_attributes": [],
                    "expected_target_count": 1,
                },
            ],
            "mllm",
        ),
    )

    assert result.clause_source == "mllm"
    assert [entry["motion"] for entry in result.structured_clauses] == ["jumps", "sits"]
    assert result.clauses == ["the dog jumps", "the dog sits"]


def test_stage1_force_single_clause_bypasses_mllm_chunker_runner() -> None:
    result = run_stage1(
        make_sample(frame_count=8, sentence="the dog jumps and then sits"),
        method=MethodConfig(use_mllm_chunker=True, force_single_clause=True),
        scorer=FakeScorer(),
        chunker_runner=lambda sample: (_ for _ in ()).throw(AssertionError(f"runner should not be called: {sample.exp_id}")),
    )

    assert result.clause_source == "rule"
    assert result.clauses == ["the dog jumps and then sits"]
