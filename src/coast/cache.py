from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from coast.config import MethodConfig, PathsConfig
from coast.datasets import SampleEntry, sample_key


@dataclass
class CacheStats:
    enabled: bool = True
    hits: int = 0
    misses: int = 0
    refreshed: int = 0
    qframe_cached: int = 0
    stage1_cached: int = 0
    clip_mask_cached: int = 0
    full_mask_cached: int = 0
    metrics_cached: int = 0

    def hit(self, kind: str) -> None:
        self.hits += 1
        self._increment_kind(kind)

    def miss(self) -> None:
        self.misses += 1

    def refresh(self) -> None:
        self.refreshed += 1

    def _increment_kind(self, kind: str) -> None:
        if kind == "qframe":
            self.qframe_cached += 1
        elif kind == "stage1":
            self.stage1_cached += 1
        elif kind == "clip_mask":
            self.clip_mask_cached += 1
        elif kind == "full_mask":
            self.full_mask_cached += 1
        elif kind == "metrics":
            self.metrics_cached += 1

    def to_summary(self) -> dict[str, Any]:
        return {
            "cache_enabled": self.enabled,
            "cache_execution": "batch_phases" if self.enabled else "off",
            "cache_phase_order": ["qframe_scores", "stage1_plans", "clip_masks", "full_masks", "metrics"]
            if self.enabled
            else [],
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "cache_refreshed": self.refreshed,
            "qframe_cached": self.qframe_cached,
            "stage1_cached": self.stage1_cached,
            "clip_mask_cached": self.clip_mask_cached,
            "full_mask_cached": self.full_mask_cached,
            "metrics_cached": self.metrics_cached,
        }


class CacheManager:
    def __init__(self, root: Path, *, enabled: bool = True, refresh: bool = False) -> None:
        self.root = root
        self.enabled = enabled
        self.refresh = refresh

    @classmethod
    def from_paths(cls, paths: PathsConfig, *, enabled: bool = True, refresh: bool = False) -> "CacheManager":
        root = Path(os.environ.get("COAST_CACHE_ROOT") or Path(paths.output_root) / "cache")
        return cls(root, enabled=enabled, refresh=refresh)

    @staticmethod
    def fingerprint(payload: Any) -> str:
        content = json.dumps(_canonicalize(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]

    def json_path(self, category: str, fingerprint: str) -> Path:
        return self.root / category / f"{fingerprint}.json"

    def dir_path(self, category: str, fingerprint: str) -> Path:
        return self.root / category / fingerprint

    def read_json(self, category: str, fingerprint: str, *, stats: CacheStats | None = None, kind: str | None = None) -> dict[str, Any] | None:
        if not self.enabled or self.refresh:
            if stats:
                if self.refresh:
                    stats.refresh()
                else:
                    stats.miss()
            return None
        path = self.json_path(category, fingerprint)
        if not path.is_file():
            if stats:
                stats.miss()
            return None
        if stats and kind:
            stats.hit(kind)
        return json.loads(path.read_text())

    def write_json(self, category: str, fingerprint: str, payload: dict[str, Any]) -> Path:
        path = self.json_path(category, fingerprint)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return path


def copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sample_signature(sample: SampleEntry) -> dict[str, Any]:
    return {
        "sample_key": sample_key(sample),
        "sentence": sample.sentence,
        "frame_names": sample.frame_names,
        "anno_ids": sample.anno_ids,
    }


def file_identity(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {"path": None, "exists": False}
    resolved = Path(path).expanduser()
    try:
        stat = resolved.stat()
    except OSError:
        return {"path": str(resolved), "exists": False}
    return {
        "path": str(resolved),
        "exists": True,
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
    }


def qframe_method_identity(method: MethodConfig) -> dict[str, Any]:
    return {
        "force_single_clause": method.force_single_clause,
        "qframe_interp": method.qframe_interp,
        "qframe_use_gumbel": method.qframe_use_gumbel,
        "qframe_query_aware": method.qframe_query_aware,
        "qframe_multi_res": method.qframe_multi_res,
        "tsg_stride": method.tsg_stride,
        "tsg_max_samples": method.tsg_max_samples,
        "tsg_mosaic_size": method.tsg_mosaic_size,
        "tsg_mosaic_mode": method.tsg_mosaic_mode,
        "tsg_mosaic_radius": method.tsg_mosaic_radius,
    }


def qframe_fingerprint(
    *,
    sample: SampleEntry,
    clauses: list[str],
    frame_indices: list[int],
    method: MethodConfig,
    scoring_mode: str,
    scorer_identity: dict[str, Any],
) -> str:
    return CacheManager.fingerprint(
        {
            "kind": "qframe_scores",
            "sample": sample_signature(sample),
            "clauses": clauses,
            "frame_indices": frame_indices,
            "method": qframe_method_identity(method),
            "scoring_mode": scoring_mode,
            "scorer": scorer_identity,
        }
    )


def stage1_fingerprint(qframe_fp: str, method: MethodConfig) -> str:
    return CacheManager.fingerprint({"kind": "stage1_plan", "qframe": qframe_fp, "method": asdict(method)})


def mask_fingerprint(kind: str, upstream_fp: str, model_identity: dict[str, Any]) -> str:
    return CacheManager.fingerprint({"kind": kind, "upstream": upstream_fp, "model": model_identity})


def metrics_fingerprint(full_mask_fp: str, gt_identity: dict[str, Any]) -> str:
    return CacheManager.fingerprint({"kind": "metrics", "full_mask": full_mask_fp, "gt": gt_identity})


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _canonicalize(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    return value


__all__ = [
    "CacheManager",
    "CacheStats",
    "copy_or_link",
    "file_identity",
    "mask_fingerprint",
    "metrics_fingerprint",
    "qframe_fingerprint",
    "qframe_method_identity",
    "sample_signature",
    "stage1_fingerprint",
]
