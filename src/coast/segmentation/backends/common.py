from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class PredictorSubprocessResult:
    masks: np.ndarray
    stdout: str
    stderr: str


class PredictorSubprocessError(RuntimeError):
    def __init__(
        self,
        *,
        category: str,
        command: list[str],
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
        detail: str = "",
    ) -> None:
        self.category = category
        self.command = list(command)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.detail = detail
        message = category
        if detail:
            message = f"{message}: {detail}"
        if returncode is not None:
            message = f"{message} (returncode={returncode})"
        if stderr:
            message = f"{message}\nstderr:\n{stderr.strip()}"
        elif stdout:
            message = f"{message}\nstdout:\n{stdout.strip()}"
        super().__init__(message)


def ensure_existing_path(path: str | Path, *, kind: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).absolute()
    if not candidate.exists():
        raise FileNotFoundError(f"{kind} missing: {candidate}")
    return candidate


def ensure_file(path: str | Path, *, kind: str) -> Path:
    resolved = ensure_existing_path(path, kind=kind)
    if not resolved.is_file():
        raise FileNotFoundError(f"{kind} is not a file: {resolved}")
    return resolved


def ensure_dir(path: str | Path, *, kind: str) -> Path:
    resolved = ensure_existing_path(path, kind=kind)
    if not resolved.is_dir():
        raise FileNotFoundError(f"{kind} is not a directory: {resolved}")
    return resolved


def dump_frames(frames: Iterable[object]) -> tuple[tempfile.TemporaryDirectory[str], Path, list[Path]]:
    from PIL import Image

    temp_dir = tempfile.TemporaryDirectory(prefix="coast_backend_frames_")
    frame_dir = Path(temp_dir.name)
    frame_paths: list[Path] = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, Image.Image):
            raise TypeError(f"Backend frames must be PIL.Image.Image, got {type(frame).__name__}")
        frame_path = frame_dir / f"{index:05d}.png"
        frame.save(frame_path)
        frame_paths.append(frame_path)
    if not frame_paths:
        temp_dir.cleanup()
        raise ValueError("Backend received no frames")
    return temp_dir, frame_dir, frame_paths


def build_backend_env(*, cuda_visible_devices: str | None, hf_offline: bool) -> dict[str, str]:
    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if hf_offline:
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env.setdefault("HF_DATASETS_OFFLINE", "1")
    else:
        env.setdefault("HF_ENDPOINT", os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com")
    return env


def run_predictor_subprocess(
    *,
    python: Path,
    predictor_script: Path,
    repo_root: Path,
    command_args: list[str],
    env: dict[str, str],
    timeout_s: float | None = None,
) -> PredictorSubprocessResult:
    with tempfile.TemporaryDirectory(prefix="coast_backend_out_") as temp_dir:
        output_npy = Path(temp_dir) / "masks.npy"
        cmd = [
            str(python),
            str(predictor_script),
            *command_args,
            "--output-npy",
            str(output_npy),
        ]
        try:
            completed = subprocess.run(
                cmd,
                check=False,
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise PredictorSubprocessError(
                category="timeout/hang",
                command=cmd,
                stdout=str(exc.stdout or ""),
                stderr=str(exc.stderr or ""),
                detail=f"predictor exceeded timeout {timeout_s}s",
            ) from exc
        if completed.returncode != 0:
            stderr = completed.stderr or ""
            stdout = completed.stdout or ""
            if completed.returncode < 0:
                sig = -completed.returncode
                try:
                    sig_name = signal.Signals(sig).name
                except ValueError:
                    sig_name = f"SIG{sig}"
                category = "predictor segfault" if sig == signal.SIGSEGV else "predictor signal failure"
                detail = f"subprocess terminated by {sig_name}"
            elif (
                "undefined symbol" in stderr
                or "ImportError" in stderr
                or "ModuleNotFoundError" in stderr
                or "cannot import name" in stderr
            ):
                category = "import/abi failure"
                detail = "predictor failed during import/runtime initialization"
            else:
                category = "nonzero exit with stderr"
                detail = "predictor exited unsuccessfully"
            raise PredictorSubprocessError(
                category=category,
                command=cmd,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                detail=detail,
            )
        if not output_npy.is_file():
            raise PredictorSubprocessError(
                category="nonzero exit with stderr",
                command=cmd,
                returncode=completed.returncode,
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
                detail="predictor completed without writing masks.npy",
            )
        masks = np.load(output_npy)
    if masks.ndim != 3:
        raise ValueError(f"Backend returned masks with shape {masks.shape}, expected [T,H,W]")
    return PredictorSubprocessResult(
        masks=masks.astype(np.uint8),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def cache_identity_payload(**payload: object) -> dict[str, object]:
    return payload


def stable_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


__all__ = [
    "build_backend_env",
    "cache_identity_payload",
    "dump_frames",
    "ensure_dir",
    "ensure_existing_path",
    "ensure_file",
    "PredictorSubprocessError",
    "PredictorSubprocessResult",
    "run_predictor_subprocess",
    "stable_json",
]
