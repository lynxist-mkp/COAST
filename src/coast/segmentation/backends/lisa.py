from __future__ import annotations

import gc
import json
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from coast.segmentation.backends.common import (
    build_backend_env,
    dump_frames,
    ensure_dir,
    ensure_file,
)


@dataclass(frozen=True)
class LisaValidation:
    repo_root: Path
    python: Path
    predictor_script: Path
    model_path: Path
    vision_pretrained: Path
    vision_tower: Path


def validate_lisa_backend(cfg) -> LisaValidation:
    backend = cfg.backend
    return LisaValidation(
        repo_root=ensure_dir(backend.repo_root, kind="lisa repo_root"),
        python=ensure_file(backend.python, kind="lisa python"),
        predictor_script=ensure_file(backend.predictor_script, kind="lisa predictor_script"),
        model_path=ensure_dir(backend.model_path, kind="lisa model_path"),
        vision_pretrained=ensure_file(backend.vision_pretrained, kind="lisa vision_pretrained"),
        vision_tower=ensure_dir(backend.vision_tower, kind="lisa vision_tower"),
    )


class LisaWorkerClient:
    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self._proc: subprocess.Popen[bytes] | None = None
        self._workspace: Path | None = None
        self._socket_path: Path | None = None
        self._log_path: Path | None = None
        self._log_fp = None
        self._requests_served = 0

    def _tail_log(self, num_lines: int = 60) -> str:
        if self._log_path is None or not self._log_path.exists():
            return ""
        try:
            lines = self._log_path.read_text(errors="ignore").splitlines()
        except Exception:
            return ""
        return "\n".join(lines[-num_lines:])

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._socket_path is not None and self._socket_path.exists():
            return
        self.close()

        self._workspace = Path(tempfile.mkdtemp(prefix="coast_lisa_worker_"))
        self._socket_path = self._workspace / "worker.sock"
        self._log_path = self._workspace / "worker.log"
        self._log_fp = open(self._log_path, "wb")

        validation = validate_lisa_backend(self._cfg)
        backend = self._cfg.backend
        cmd = [
            str(validation.python),
            str(validation.predictor_script),
            "--socket-path",
            str(self._socket_path),
            "--version",
            str(validation.model_path),
            "--vision-pretrained",
            str(validation.vision_pretrained),
            "--vision-tower",
            str(validation.vision_tower),
            "--precision",
            backend.precision,
            "--device",
            backend.device,
            "--conv-type",
            "llava_v1",
            "--image-size",
            "1024",
            "--model-max-length",
            "512",
            "--max-new-tokens",
            "256",
            "--threshold",
            "0.0",
        ]
        if backend.load_in_8bit:
            cmd.append("--load-in-8bit")
        if backend.load_in_4bit:
            cmd.append("--load-in-4bit")
        cmd.append("--use-mm-start-end")

        env = build_backend_env(
            cuda_visible_devices=backend.cuda_visible_devices,
            hf_offline=backend.hf_offline,
        )
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(validation.repo_root),
            env=env,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
        )

        deadline = time.time() + 180.0
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"LISA worker exited during startup.\n{self._tail_log()}")
            if self._socket_path.exists():
                try:
                    response = self._send_request({"command": "ping"}, timeout=2.0)
                except Exception:
                    time.sleep(0.25)
                    continue
                if response.get("ok"):
                    self._requests_served = 0
                    return
            time.sleep(0.25)
        raise TimeoutError(f"LISA worker did not become ready within 180s.\n{self._tail_log()}")

    def _send_request(self, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
        if self._socket_path is None:
            raise RuntimeError("LISA worker socket is not initialized")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(self._socket_path))
            sock.sendall(json.dumps(payload).encode("utf-8"))
            sock.shutdown(socket.SHUT_WR)
            chunks: list[bytes] = []
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
        if not chunks:
            raise RuntimeError("LISA worker returned an empty response")
        return json.loads(b"".join(chunks).decode("utf-8"))

    def predict(self, *, text: str, frame_paths: list[Path]) -> np.ndarray:
        if self._requests_served >= self._cfg.backend.worker_max_requests:
            self.close()
        self.start()
        with tempfile.TemporaryDirectory(prefix="coast_lisa_masks_") as temp_dir:
            output_npy = Path(temp_dir) / "masks.npy"
            response = self._send_request(
                {
                    "command": "predict",
                    "text": text,
                    "frame_paths": [str(path) for path in frame_paths],
                    "output_npy": str(output_npy),
                }
            )
            if not response.get("ok"):
                raise RuntimeError(
                    f"LISA worker predict failed: {response.get('error')}\n{response.get('traceback', '')}\n{self._tail_log()}"
                )
            if not output_npy.exists():
                raise RuntimeError("LISA worker completed without writing masks.npy")
            masks = np.load(output_npy)
        self._requests_served += 1
        if masks.ndim != 3:
            raise ValueError(f"LISA worker returned masks with shape {masks.shape}, expected [T,H,W]")
        return masks.astype(np.uint8)

    def close(self) -> None:
        if self._socket_path is not None and self._socket_path.exists():
            try:
                self._send_request({"command": "shutdown"}, timeout=5.0)
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
        if self._workspace is not None and self._workspace.exists():
            for child in self._workspace.iterdir():
                try:
                    child.unlink()
                except Exception:
                    pass
            try:
                self._workspace.rmdir()
            except Exception:
                pass
        self._proc = None
        self._workspace = None
        self._socket_path = None
        self._log_path = None
        self._log_fp = None
        gc.collect()


class LISASegmenter:
    name: str = "lisa"

    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self._client = LisaWorkerClient(cfg) if cfg.backend.worker_enabled else None

    def predict_clip_masks(self, frames: list[Any], text: str) -> dict[str, Any]:
        temp_dir, _frame_dir, frame_paths = dump_frames(frames)
        try:
            if self._client is not None:
                masks = self._client.predict(text=text, frame_paths=frame_paths)
            else:
                validation = validate_lisa_backend(self._cfg)
                backend = self._cfg.backend
                frame_list_file = _frame_dir / "frame_paths.txt"
                frame_list_file.write_text("\n".join(str(path) for path in frame_paths) + "\n")
                env = build_backend_env(
                    cuda_visible_devices=backend.cuda_visible_devices,
                    hf_offline=backend.hf_offline,
                )
                outcome = run_predictor_subprocess(
                    python=validation.python,
                    predictor_script=validation.repo_root / "tools" / "predict_clip.py",
                    repo_root=validation.repo_root,
                    command_args=[
                        "--text",
                        text,
                        "--frame-list-file",
                        str(frame_list_file),
                        "--version",
                        str(validation.model_path),
                        "--vision-pretrained",
                        str(validation.vision_pretrained),
                        "--vision-tower",
                        str(validation.vision_tower),
                        "--precision",
                        backend.precision,
                        "--device",
                        backend.device,
                    ],
                    env=env,
                )
                masks = outcome.masks
            return {"masks": masks, "prediction_text": ""}
        finally:
            temp_dir.cleanup()

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


from coast.segmentation.backends.common import run_predictor_subprocess


__all__ = ["LISASegmenter", "LisaWorkerClient", "validate_lisa_backend"]
