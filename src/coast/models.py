from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    key: str
    path: str
    files: list[str]
    optional: bool = False
    description: str = ""


@dataclass(frozen=True)
class ModelCheck:
    key: str
    path: str
    ok: bool
    missing: list[str]
    optional: bool = False


def validate_model_registry(models: dict[str, ModelSpec]) -> dict[str, ModelCheck]:
    checks: dict[str, ModelCheck] = {}
    for key, spec in models.items():
        root = Path(spec.path)
        missing: list[str] = []
        if not root.exists():
            missing.append(".")
        for rel_path in spec.files:
            if not (root / rel_path).exists():
                missing.append(rel_path)
        checks[key] = ModelCheck(
            key=key,
            path=spec.path,
            ok=not missing,
            missing=missing,
            optional=spec.optional,
        )
    return checks


__all__ = ["ModelCheck", "ModelSpec", "validate_model_registry"]
