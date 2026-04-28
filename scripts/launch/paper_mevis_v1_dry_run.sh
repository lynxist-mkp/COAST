#!/usr/bin/env bash
set -euo pipefail

uv run coast run --experiment paper/mevis_v1_main --dry-run
