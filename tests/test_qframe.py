from __future__ import annotations

from pathlib import Path

import pytest

from coast.config import MethodConfig
from coast.datasets import SampleEntry
from coast.scoring.qframe import QFrameScorer, resolve_longclip_checkpoint, resolve_longclip_root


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
