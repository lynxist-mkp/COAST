from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from coast.segmentation.backends.common import (
    PredictorSubprocessError,
    build_backend_env,
    dump_frames,
    ensure_dir,
    ensure_file,
)


@dataclass(frozen=True)
class ReferDINORuntimeStatus:
    mode: str
    detail: str
    extension_import_error: str | None = None


@dataclass(frozen=True)
class ReferDINOValidation:
    repo_root: Path
    python: Path
    predictor_script: Path
    config_path: Path
    checkpoint: Path
    runtime: ReferDINORuntimeStatus


_CONFIG_BY_FAMILY = {
    "ytvos": "configs/ytvos_swinb.yaml",
    "davis": "configs/davis_swinb.yaml",
    "long_rvos": "configs/mevis_swinb.yaml",
    "mevis": "configs/mevis_swinb.yaml",
}

_CHECKPOINT_BY_FAMILY = {
    "ytvos": "ckpt/ryt_swinb.pth",
    "davis": "ckpt/ryt_mevis_swinb.pth",
    "long_rvos": "ckpt/ryt_mevis_swinb.pth",
    "mevis": "ckpt/ryt_mevis_swinb.pth",
}


def _default_config_rel(dataset_family: str) -> str:
    return _CONFIG_BY_FAMILY.get(dataset_family, "configs/mevis_swinb.yaml")


def _default_checkpoint_rel(dataset_family: str) -> str:
    return _CHECKPOINT_BY_FAMILY.get(dataset_family, "ckpt/ryt_mevis_swinb.pth")


def resolve_referdino_paths(cfg) -> tuple[Path, Path]:
    backend = cfg.backend
    repo_root = ensure_dir(backend.repo_root, kind="referdino repo_root")
    config_rel = backend.config_path or _default_config_rel(cfg.dataset.family)
    checkpoint_rel = backend.checkpoint or _default_checkpoint_rel(cfg.dataset.family)
    config_path = Path(config_rel).expanduser()
    checkpoint_path = Path(checkpoint_rel).expanduser()
    if not config_path.is_absolute():
        config_path = (repo_root / config_path).resolve()
    if not checkpoint_path.is_absolute():
        checkpoint_path = (repo_root / checkpoint_path).resolve()
    if not checkpoint_path.exists():
        fallback = (repo_root / "ckpt" / "ryt_mevis_swinb.pth").resolve()
        if fallback.exists():
            checkpoint_path = fallback
    return config_path, checkpoint_path


def detect_referdino_runtime(python: Path, repo_root: Path) -> ReferDINORuntimeStatus:
    probe = """
import json
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
sys.path.insert(0, str(repo_root))

try:
    from models.GroundingDINO.ms_deform_attn import describe_msda_runtime
except Exception as exc:
    print(json.dumps({
        "mode": "broken",
        "detail": f"failed to import ReferDINO runtime: {exc}",
        "extension_import_error": repr(exc),
    }))
    raise SystemExit(0)

print(json.dumps(describe_msda_runtime()))
"""
    completed = subprocess.run(
        [str(python), "-c", probe, str(repo_root)],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    stdout = completed.stdout.strip()
    if completed.returncode != 0:
        detail = completed.stderr.strip() or stdout or "runtime probe failed"
        return ReferDINORuntimeStatus(mode="broken", detail=detail, extension_import_error=detail)
    last_line = stdout.splitlines()[-1] if stdout else ""
    try:
        payload = json.loads(last_line)
    except json.JSONDecodeError:
        detail = completed.stderr.strip() or stdout or "runtime probe returned invalid payload"
        return ReferDINORuntimeStatus(mode="broken", detail=detail, extension_import_error=detail)
    mode = str(payload.get("mode") or "broken")
    detail = str(payload.get("detail") or mode)
    import_error = payload.get("extension_import_error")
    return ReferDINORuntimeStatus(
        mode=mode,
        detail=detail,
        extension_import_error=(str(import_error) if import_error else None),
    )


def _probe_referdino_extension_runtime(python: Path, repo_root: Path) -> ReferDINORuntimeStatus:
    probe = """
import json
import sys
from pathlib import Path

import torch

repo_root = Path(sys.argv[1])
sys.path.insert(0, str(repo_root))

from models.GroundingDINO.ms_deform_attn import MultiScaleDeformableAttnFunction

shapes = torch.as_tensor([(2, 2)], dtype=torch.long, device='cuda')
level_start_index = torch.as_tensor([0], dtype=torch.long, device='cuda')
value = torch.rand(1, 4, 1, 2, device='cuda')
sampling_locations = torch.rand(1, 1, 1, 1, 1, 2, device='cuda')
attention_weights = torch.rand(1, 1, 1, 1, 1, device='cuda')
attention_weights = attention_weights / attention_weights.sum(-1, keepdim=True).sum(-2, keepdim=True)
_ = MultiScaleDeformableAttnFunction.apply(
    value,
    shapes,
    level_start_index,
    sampling_locations,
    attention_weights,
    1,
)
torch.cuda.synchronize()
print(json.dumps({"mode": "cuda_extension", "detail": "extension self-test passed"}))
"""
    completed = subprocess.run(
        [str(python), "-c", probe, str(repo_root)],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        return ReferDINORuntimeStatus(mode="cuda_extension", detail="extension self-test passed")
    stderr = completed.stderr.strip()
    stdout = completed.stdout.strip()
    detail = stderr or stdout or "extension self-test failed"
    return ReferDINORuntimeStatus(
        mode="pytorch_fallback",
        detail=f"extension self-test failed; using pytorch fallback ({detail})",
        extension_import_error=detail,
    )


def validate_referdino_backend(cfg) -> ReferDINOValidation:
    backend = cfg.backend
    repo_root = ensure_dir(backend.repo_root, kind="referdino repo_root")
    python = ensure_file(backend.python, kind="referdino python")
    predictor_script = ensure_file(backend.predictor_script, kind="referdino predictor_script")
    config_path, checkpoint_path = resolve_referdino_paths(cfg)
    runtime = detect_referdino_runtime(python, repo_root)
    if runtime.mode == "cuda_extension":
        runtime = _probe_referdino_extension_runtime(python, repo_root)
    if runtime.mode == "broken":
        raise RuntimeError(runtime.detail)
    return ReferDINOValidation(
        repo_root=repo_root,
        python=python,
        predictor_script=predictor_script,
        config_path=ensure_file(config_path, kind="referdino config_path"),
        checkpoint=ensure_file(checkpoint_path, kind="referdino checkpoint"),
        runtime=runtime,
    )


class ReferDINOSegmenter:
    """ReferDINO segmentation backend backed by a *persistent* subprocess.

    The model is loaded once when the first ``predict_clip_masks`` call is made
    and stays warm for all subsequent calls within the same process.  This
    eliminates the per-sample model-load penalty (~30-60 s) that the one-shot
    ``predict_clip.py`` subprocess model suffered from.
    """

    name: str = "referdino"

    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self._validation = validate_referdino_backend(cfg)
        self.runtime_mode = self._validation.runtime.mode
        self._proc: subprocess.Popen | None = None
        # Start the persistent server immediately so it is ready before any
        # predict_clip_masks calls arrive.
        self._ensure_server()

    def predict_clip_masks(self, frames: list[Any], text: str) -> dict[str, Any]:
        self._ensure_server()
        temp_dir, frame_dir, _frame_paths = dump_frames(frames)
        try:
            with tempfile.NamedTemporaryFile(suffix=".npy", prefix="coast_rd_", delete=False) as _tmp:
                output_npy = _tmp.name
            return self._process_job(frame_dir, text, output_npy, temp_dir)
        except Exception as exc:
            category = getattr(exc, "category", "")
            if self.runtime_mode == "cuda_extension" and category == "predictor segfault":
                self.runtime_mode = "pytorch_fallback"
                self._restart_server(force_pytorch_msda=True)
                temp_dir2, frame_dir2, _ = dump_frames(frames)
                try:
                    return self._process_job(frame_dir2, text, output_npy, temp_dir2)
                finally:
                    temp_dir2.cleanup()
            raise
        finally:
            temp_dir.cleanup()

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=10)
        except Exception:
            self._proc.kill()
            self._proc.wait()
        self._proc = None

    # ------------------------------------------------------------------

    def _ensure_server(self) -> None:
        if self._proc is not None:
            return
        self._start_server()

    def _start_server(self, *, force_pytorch_msda: bool = False) -> None:
        backend = self._cfg.backend
        env = build_backend_env(
            cuda_visible_devices=backend.cuda_visible_devices,
            hf_offline=backend.hf_offline,
        )
        # Override with direct assignment (setdefault may not catch all cases).
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        if force_pytorch_msda or self.runtime_mode == "pytorch_fallback":
            env["REFERDINO_FORCE_PYTORCH_MSDA"] = "1"

        server_script = str(self._validation.repo_root / "tools" / "predict_clip_server.py")
        cmd = [
            str(self._validation.python),
            server_script,
            "--config-path",
            str(self._validation.config_path),
            "--checkpoint",
            str(self._validation.checkpoint),
            "--device",
            backend.device,
            *(["--enable-amp"] if backend.enable_amp else []),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self._validation.repo_root),
            env=env,
        )

        # Read lines until the JSON "ready" signal (skip model-loading chatter).
        ready = None
        for _ in range(200):  # safety limit
            ready_line = self._proc.stdout.readline()
            if not ready_line:
                break
            line = ready_line.strip()
            if line.startswith("{"):
                try:
                    ready = json.loads(line)
                    if ready.get("status") == "ready":
                        break
                except json.JSONDecodeError:
                    pass
        if ready is None or ready.get("status") != "ready":
            stderr = ""
            try:
                stderr = self._proc.stderr.read()
            except Exception:
                pass
            self._proc.kill()
            self._proc.wait()
            self._proc = None
            raise RuntimeError(f"ReferDINO server failed to start: {stderr.strip() or 'no ready signal'}")
        self.runtime_mode = ready.get("msda_mode", self.runtime_mode)

    def _restart_server(self, *, force_pytorch_msda: bool) -> None:
        self.close()
        self._start_server(force_pytorch_msda=force_pytorch_msda)

    def _process_job(self, frame_dir: Path, text: str, output_npy: str, temp_dir) -> dict[str, Any]:
        job = json.dumps({"input_dir": str(frame_dir), "text": text, "output_npy": output_npy})
        try:
            self._proc.stdin.write(job + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError:
            stderr = ""
            try:
                stderr = self._proc.stderr.read()
            except Exception:
                pass
            self._proc.wait()
            self._proc = None
            raise PredictorSubprocessError(
                category="predictor segfault" if self._proc and self._proc.returncode and self._proc.returncode < 0 else "nonzero exit with stderr",
                command=["(ReferDINO server)"],
                returncode=self._proc.returncode if self._proc else None,
                stderr=stderr,
                detail="ReferDINO server died during processing",
            )

        result_line = self._proc.stdout.readline()
        result = None
        if result_line:
            line = result_line.strip()
            if line.startswith("{"):
                try:
                    result = json.loads(line)
                except json.JSONDecodeError:
                    result = None
        if result is None:
            stderr = ""
            try:
                stderr = self._proc.stderr.read()
            except Exception:
                pass
            returncode = None
            try:
                self._proc.wait(timeout=5)
                returncode = self._proc.returncode
            except Exception:
                self._proc.kill()
                self._proc.wait()
            self._proc = None
            raise PredictorSubprocessError(
                category="predictor segfault" if returncode and returncode < 0 else "nonzero exit with stderr",
                command=["(ReferDINO server)"],
                returncode=returncode,
                stderr=stderr,
                detail=f"ReferDINO server closed stdout unexpectedly. Last line: {result_line.strip() if result_line else '<empty>'}",
            )

        if result.get("status") != "ok":
            raise PredictorSubprocessError(
                category="nonzero exit with stderr",
                command=["(ReferDINO server)"],
                detail=result.get("message", "Unknown server error"),
            )

        masks = np.load(output_npy)
        try:
            Path(output_npy).unlink()
        except Exception:
            pass

        return {
            "masks": masks,
            "prediction_text": "",
            "runtime_mode": self.runtime_mode,
            "stdout": "",
        }


__all__ = [
    "ReferDINORuntimeStatus",
    "ReferDINOSegmenter",
    "ReferDINOValidation",
    "detect_referdino_runtime",
    "resolve_referdino_paths",
    "validate_referdino_backend",
]
