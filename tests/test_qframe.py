from __future__ import annotations

from pathlib import Path

import pytest

from coast.config import MethodConfig
from coast.datasets import SampleEntry
from coast.scoring.qframe import (
    QFrameScorer,
    SampleBatchMapping,
    resolve_longclip_checkpoint,
    resolve_longclip_root,
    score_images_with_longclip_batched,
)


def test_longclip_root_resolves_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "Long-CLIP"
    (root / "model").mkdir(parents=True)
    (root / "model" / "longclip.py").write_text("")
    monkeypatch.setenv("COAST_LONGCLIP_ROOT", str(root))

    assert resolve_longclip_root(None) == root


def test_longclip_checkpoint_uses_model_registry() -> None:
    assert resolve_longclip_checkpoint("/models/BeichenZhang/LongCLIP-L") == Path(
        "/models/BeichenZhang/LongCLIP-L/longclip-L.pt"
    )
    assert resolve_longclip_checkpoint("/models/BeichenZhang/LongCLIP-L/longclip-L.pt") == Path(
        "/models/BeichenZhang/LongCLIP-L/longclip-L.pt"
    )


def test_qframe_scorer_validates_longclip_repo_before_importing_runtime(tmp_path: Path) -> None:
    scorer = QFrameScorer(
        method=MethodConfig(),
        longclip_root=tmp_path / "missing",
        checkpoint=tmp_path / "longclip-L.pt",
    )
    sample = SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id="0",
        sentence="object",
        frame_dir=tmp_path,
        frame_names=["00000"],
        anno_ids=None,
    )

    with pytest.raises(RuntimeError, match="Long-CLIP repo is missing"):
        scorer.score_sample_entry(sample=sample, clauses=["object"], frame_indices=[0])


class TestSampleBatchMapping:
    def test_fields(self) -> None:
        mapping = SampleBatchMapping(
            sample_idx=0,
            clause_slice=slice(0, 3),
            mosaic_slice=slice(0, 10),
            frame_indices=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45],
            clauses=["clause_a", "clause_b", "clause_c"],
        )
        assert mapping.sample_idx == 0
        assert mapping.clause_slice == slice(0, 3)
        assert mapping.mosaic_slice == slice(0, 10)
        assert len(mapping.frame_indices) == 10
        assert mapping.clauses == ["clause_a", "clause_b", "clause_c"]


def test_score_images_with_longclip_batched_empty() -> None:
    result = score_images_with_longclip_batched(
        samples_inputs=[],
        method=MethodConfig(),
        longclip_root=Path("/nonexistent"),
        checkpoint=Path("/nonexistent"),
    )
    assert result == []
