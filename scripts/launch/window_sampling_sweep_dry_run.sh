#!/usr/bin/env bash
set -euo pipefail

uv run coast sweep --sweep configs/sweeps/window_sampling.yaml --dry-run
