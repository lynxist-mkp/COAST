from __future__ import annotations

from importlib import import_module
from pathlib import Path

from coast.cache import CacheManager
from coast.datasets import SampleEntry


def _chunker_module():
    return import_module("coast.methods.mllm_chunker")


def _sample(exp_id: str, sentence: str = "the dog jumps and then sits") -> SampleEntry:
    return SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id=exp_id,
        sentence=sentence,
        frame_dir=Path("/tmp/frames"),
        frame_names=[f"{idx:05d}" for idx in range(8)],
        anno_ids=[1],
    )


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


def test_precompute_chunker_outputs_reuses_cache_and_refreshes(tmp_path: Path, monkeypatch) -> None:
    module = _chunker_module()
    samples = [_sample("0"), _sample("1")]
    calls: list[str] = []

    def fake_chunk(sample, *, cache, model_key, model_path, generation_kwargs=None, fallback_to_rule=True, attn_impl=None, resize_long_edge=None):
        del cache, generation_kwargs, fallback_to_rule, attn_impl, resize_long_edge
        calls.append(sample.exp_id)
        return (
            [f"clause-{sample.exp_id}"],
            module.build_structured_clauses([f"clause-{sample.exp_id}"]),
            module.CLAUSE_SOURCE_MLLM,
        )

    def fake_batch_chunk(samples, *, model_key, model_path, generation_kwargs=None, fallback_to_rule=True, attn_impl=None, resize_long_edge=None):
        del model_key, model_path, generation_kwargs, fallback_to_rule, attn_impl, resize_long_edge
        results: list[tuple[list[str], list[dict], str]] = []
        for sample in samples:
            calls.append(sample.exp_id)
            results.append((
                [f"clause-{sample.exp_id}"],
                module.build_structured_clauses([f"clause-{sample.exp_id}"]),
                module.CLAUSE_SOURCE_MLLM,
            ))
        return results

    monkeypatch.setattr(module, "chunk_sample_with_mllm", fake_chunk)
    monkeypatch.setattr(module, "chunk_samples_batch", fake_batch_chunk)

    cache = CacheManager(tmp_path / "cache")
    first = module.precompute_chunker_outputs(
        samples,
        cache=cache,
        model_key="qwen3_vl_4b_instruct",
        model_path="/models/qwen3",
        batch_size=2,
    )

    assert calls == ["0", "1"]
    assert first["mevis/vid1/0"][0] == ["clause-0"]
    assert first["mevis/vid1/1"][0] == ["clause-1"]

    calls.clear()
    second = module.precompute_chunker_outputs(
        samples,
        cache=cache,
        model_key="qwen3_vl_4b_instruct",
        model_path="/models/qwen3",
        batch_size=2,
    )

    assert calls == []
    assert second == first

    calls.clear()
    refreshed = module.precompute_chunker_outputs(
        samples,
        cache=CacheManager(tmp_path / "cache", refresh=True),
        model_key="qwen3_vl_4b_instruct",
        model_path="/models/qwen3",
        batch_size=1,
    )

    assert calls == ["0", "1"]
    assert refreshed == first


def test_precompute_chunker_outputs_falls_back_to_rule_when_runtime_fails(tmp_path: Path, monkeypatch) -> None:
    module = _chunker_module()
    sample = _sample("0", sentence="the dog jumps and then sits")

    def fake_chunk(sample, *, cache, model_key, model_path, generation_kwargs=None, fallback_to_rule=True):
        del sample, cache, model_key, model_path, generation_kwargs, fallback_to_rule
        raise RuntimeError("boom")

    monkeypatch.setattr(module, "chunk_sample_with_mllm", fake_chunk)

    outputs = module.precompute_chunker_outputs(
        [sample],
        cache=CacheManager(tmp_path / "cache"),
        model_key="qwen3_vl_4b_instruct",
        model_path="/models/qwen3",
        batch_size=1,
        fallback_to_rule=True,
    )

    sub_queries, structured, source = outputs["mevis/vid1/0"]
    assert sub_queries == ["the dog jumps", "sits"]
    assert [entry["clause_text"] for entry in structured] == sub_queries
    assert source == module.CLAUSE_SOURCE_FALLBACK


def test_ensure_nonempty_clauses_returns_clauses_when_valid() -> None:
    module = _chunker_module()
    clauses = [
        {"id": 1, "clause_text": "the dog jumps", "target_entity": "the dog"},
        {"id": 2, "clause_text": "the dog sits", "target_entity": "the dog"},
    ]
    result_clauses, sub_queries = module._ensure_nonempty_clauses("the dog jumps and then sits", clauses)
    assert sub_queries == ["the dog jumps", "the dog sits"]
    assert result_clauses == clauses


def test_ensure_nonempty_clauses_falls_back_to_single_clause_when_empty() -> None:
    module = _chunker_module()
    result_clauses, sub_queries = module._ensure_nonempty_clauses("the dog jumps", [])
    assert sub_queries == ["the dog jumps"]
    assert result_clauses[0]["clause_text"] == "the dog jumps"
    assert result_clauses[0]["target_entity"] == "the dog jumps"
    assert result_clauses[0]["id"] == 1
    assert result_clauses[0]["motion"] == ""


def test_ensure_nonempty_clauses_filters_empty_clause_text() -> None:
    module = _chunker_module()
    # Truly empty string clause_text — filtered out by truthiness check
    clauses = [
        {"id": 1, "clause_text": "", "target_entity": ""},
        {"id": 2, "clause_text": "", "target_entity": ""},
    ]
    result_clauses, sub_queries = module._ensure_nonempty_clauses("the dog jumps and then sits", clauses)
    assert sub_queries == ["the dog jumps and then sits"]
    assert result_clauses[0]["clause_text"] == "the dog jumps and then sits"


def test_parse_clause_payload_with_source_uses_ensure_nonempty() -> None:
    module = _chunker_module()
    sub_queries, clauses, source = module._parse_clause_payload_with_source(
        '{"clauses": [{"id": 1, "clause_text": ""}]}',
        expression="the dog jumps and then sits",
    )
    assert sub_queries == ["the dog jumps and then sits"]
    assert clauses[0]["clause_text"] == "the dog jumps and then sits"
    assert source == module.CLAUSE_SOURCE_MLLM
