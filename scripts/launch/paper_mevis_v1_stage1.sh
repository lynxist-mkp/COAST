#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-stage1_smoke}"
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --run-id "${RUN_ID}"
