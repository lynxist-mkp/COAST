#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

TORCH_BACKEND="${UV_TORCH_BACKEND:-auto}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/mnt/csip-500/share/fuyijun/.uv-cache}"
echo "UV_CACHE_DIR=${UV_CACHE_DIR}"

run_cmd() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '%s ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

run_cmd uv sync --group dev
run_cmd uv pip install "torch>=2.7,<2.9" "torchvision>=0.22,<0.24" "ftfy>=6.3" "hydra-core>=1.3" "omegaconf>=2.3" "pillow>=10" "setuptools<81" "transformers>=4.56,<5" "qwen-vl-utils>=0.0.11" "tqdm>=4.67" "vllm>=0.10,<0.11" "--torch-backend=${TORCH_BACKEND}"

if [[ "${COAST_SKIP_FLASH_ATTN:-0}" == "1" ]]; then
  echo "COAST_SKIP_FLASH_ATTN=1: skipping FlashAttention prebuilt wheel install"
else
  run_cmd uv run python scripts/env/install_flash_attn_prebuilt.py
fi

run_cmd uv run coast doctor --strict-gpu
