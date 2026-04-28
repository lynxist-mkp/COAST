#!/usr/bin/env bash
set -euo pipefail

uv run coast export-keys --dataset mevis --split valid_u --out keys/mevis_v1.txt
