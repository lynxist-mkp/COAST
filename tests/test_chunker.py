from __future__ import annotations

from importlib import import_module
from pathlib import Path


def _chunker_module():
    return import_module("coast.methods.mllm_chunker")


def test_parse_clause_payload_normalizes_structured_json() -> None:
    module = _chunker_module()

    sub_queries, clauses = module.parse_clause_payload(
        """
        {
          "clauses": [
            {
              "id": 1,
              "target_entity": "the dog",
              "motion": "jumps",
              "context_entities": ["the yard"],
              "pose_or_attributes": ["brown"],
              "expected_target_count": 1,
              "clause_text": "the dog jumps"
            },
            {
              "id": 2,
              "target_entity": "the dog",
              "motion": "sits",
              "context_entities": [],
              "pose_or_attributes": ["facing left"],
              "expected_target_count": 1,
              "clause_text": "the dog sits"
            }
          ]
        }
        """
    )

    assert sub_queries == ["the dog jumps", "the dog sits"]
    assert clauses[0]["target_entity"] == "the dog"
    assert clauses[1]["motion"] == "sits"


def test_parse_clause_payload_falls_back_to_bullets_and_rule_split() -> None:
    module = _chunker_module()

    bullet_queries, bullet_clauses = module.parse_clause_payload(
        """
        1. the dog jumps
        2. the dog sits
        """,
        expression="the dog jumps and then sits",
    )
    fallback_queries, fallback_clauses = module.parse_clause_payload(
        "not valid json or bullets",
        expression="the dog jumps and then sits",
    )

    assert bullet_queries == ["the dog jumps", "the dog sits"]
    assert [entry["clause_text"] for entry in bullet_clauses] == bullet_queries
    assert fallback_queries == ["the dog jumps", "sits"]
    assert [entry["clause_text"] for entry in fallback_clauses] == fallback_queries


def test_chunker_cache_signature_tracks_prompt_and_generation_inputs() -> None:
    module = _chunker_module()
    frame_dir = Path("/tmp/frames")
    base = module.build_chunker_cache_signature(
        sample_key="mevis/vid1/0",
        sentence="the dog jumps and then sits",
        frame_dir=frame_dir,
        frame_count=8,
        context_indices=[2, 5],
        model_key="qwen3_vl_4b_instruct",
        model_path="/models/qwen3",
        generation_kwargs={"max_new_tokens": 1024, "do_sample": True},
        system_prompt="system",
        user_prompt_template="user",
    )
    changed_prompt = module.build_chunker_cache_signature(
        sample_key="mevis/vid1/0",
        sentence="the dog jumps and then sits",
        frame_dir=frame_dir,
        frame_count=8,
        context_indices=[2, 5],
        model_key="qwen3_vl_4b_instruct",
        model_path="/models/qwen3",
        generation_kwargs={"max_new_tokens": 1024, "do_sample": True},
        system_prompt="system-v2",
        user_prompt_template="user",
    )
    changed_generation = module.build_chunker_cache_signature(
        sample_key="mevis/vid1/0",
        sentence="the dog jumps and then sits",
        frame_dir=frame_dir,
        frame_count=8,
        context_indices=[2, 5],
        model_key="qwen3_vl_4b_instruct",
        model_path="/models/qwen3",
        generation_kwargs={"max_new_tokens": 256, "do_sample": False},
        system_prompt="system",
        user_prompt_template="user",
    )

    assert changed_prompt != base
    assert changed_generation != base
