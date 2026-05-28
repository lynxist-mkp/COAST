#!/usr/bin/env bash
# =============================================================================
# COAST J&F Performance Reproduction Script
# =============================================================================
# This script reproduces COAST's J&F performance on all 5 datasets:
#   1. MeViS V1 (valid_u split, 793 samples)
#   2. MeViS V2 (valid_u split, 869 samples)
#   3. Ref-DAVIS17 (valid split)
#   4. Ref-YTVOS (valid split)
#   5. Long-RVOS (valid split)
#
# Note: ReVOS is excluded because its experiment status is "needs_baseline"
#       (dataset assets not yet verified)
#
# Usage:
#   # Dry-run to validate config
#   ./scripts/reproduce_jf.sh --dry-run
#
#   # Run all datasets
#   ./scripts/reproduce_jf.sh
#
#   # Run a specific dataset
#   ./scripts/reproduce_jf.sh --dataset mevis_v1
#   ./scripts/reproduce_jf.sh --dataset mevis_v2
#   ./scripts/reproduce_jf.sh --dataset davis17
#   ./scripts/reproduce_jf.sh --dataset ytvos
#   ./scripts/reproduce_jf.sh --dataset longrvos
#
#   # Run with custom options
#   ./scripts/reproduce_jf.sh --sam2-parallel-workers -1 --max-samples 5
# =============================================================================

set -euo pipefail

# Default options
DRY_RUN=""
DATASET_FILTER=""
EXTRA_ARGS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)
            DRY_RUN="--dry-run"
            shift
            ;;
        --dataset)
            DATASET_FILTER="$2"
            shift 2
            ;;
        *)
            # Pass remaining args to coast
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Define all experiments
declare -A EXPERIMENTS=(
    # MeViS V1 - COAST main method with LongCLIP scoring
    ["mevis_v1"]="paper/mevis_v1_main"
    # MeViS V2 - COAST main method with LongCLIP scoring
    ["mevis_v2"]="paper/mevis_v2_main"
    # Ref-DAVIS17
    ["davis17"]="paper/davis17_main"
    # Ref-YTVOS
    ["ytvos"]="paper/ytvos_main"
    # Long-RVOS
    ["longrvos"]="paper/longrvos_main"
)

# Define splits for each dataset (for display)
declare -A SPLITS=(
    ["mevis_v1"]="valid_u"
    ["mevis_v2"]="valid_u"
    ["davis17"]="val"
    ["ytvos"]="valid"
    ["longrvos"]="valid"
)

# Function to run a single experiment
run_experiment() {
    local name=$1
    local experiment=$2
    local split=${SPLITS[$name]}

    echo ""
    echo "================================================================="
    echo "Running: $name"
    echo "  Experiment: $experiment"
    echo "  Split: $split"
    echo "================================================================="
    echo ""

    # Build command
    local cmd="uv run coast run --experiment $experiment --stage stage2"

    # Add scoring mode (qframe = LongCLIP, the default for COAST)
    cmd="$cmd --scoring-mode qframe"

    # Add SAM2 parallel workers for GPU optimization
    cmd="$cmd --sam2-parallel-workers -1"

    # Add any extra arguments
    if [[ -n "$EXTRA_ARGS" ]]; then
        cmd="$cmd $EXTRA_ARGS"
    fi

    # Add dry-run if specified
    if [[ -n "$DRY_RUN" ]]; then
        cmd="$cmd $DRY_RUN"
    fi

    echo "Command: $cmd"
    echo ""

    # Run the command
    eval $cmd

    echo ""
    echo "✓ Completed: $name"
    echo ""
}

# Main execution
echo "================================================================="
echo "COAST J&F Performance Reproduction"
echo "================================================================="
echo ""
echo "This script runs COAST on 5 datasets to reproduce J&F metrics."
echo "Using scoring mode: qframe (LongCLIP)"
echo "Using SAM2 parallel workers: -1 (auto)"
echo ""

if [[ -n "$DRY_RUN" ]]; then
    echo "Mode: DRY RUN (no actual execution)"
    echo ""
fi

# Run experiments
if [[ -n "$DATASET_FILTER" ]]; then
    # Run specific dataset
    if [[ -z "${EXPERIMENTS[$DATASET_FILTER]+x}" ]]; then
        echo "Error: Unknown dataset '$DATASET_FILTER'"
        echo "Available datasets: ${!EXPERIMENTS[*]}"
        exit 1
    fi
    run_experiment "$DATASET_FILTER" "${EXPERIMENTS[$DATASET_FILTER]}"
else
    # Run all datasets in order
    for name in mevis_v1 mevis_v2 davis17 ytvos longrvos; do
        run_experiment "$name" "${EXPERIMENTS[$name]}"
    done
fi

echo ""
echo "================================================================="
echo "All experiments completed!"
echo "================================================================="
echo ""
echo "Results are stored in: runs/<experiment>/<run_id>/"
echo ""
echo "To view results:"
echo "  uv run coast web --host 127.0.0.1 --port 8123"
echo ""
echo "To analyze a specific run:"
echo "  uv run python scripts/reports/verify_run.py runs/<experiment>/<run_id>"
echo "  uv run python scripts/reports/analyze_failures.py runs/<experiment>/<run_id>"
echo ""
