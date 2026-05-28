#!/usr/bin/env python3
"""Three-dataset keyframe comparison visualization.

Compares keyframe selection across 3 methods (ours, uniform, top-k)
on 3 datasets (MeViS, YouTube-VOS, ReVOS).

Usage:
    python scripts/run_tools/vis_keyframe_compare.py \
        --mevis-ours runs/paper_mevis_v2_main/<run_id> \
        --mevis-uniform runs/paper_mevis_v2_ablation_no_score/<run_id> \
        ... \
        --mevis-sample "mevis/0046/1" \
        --ytvos-sample "youtubevos/..." \
        --revos-sample "revos/..." \
        --output paperFigures/fig_keyframe_compare.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle

_FRAME_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

CLAUSE_COLORS = [
    "#E63946",  # Red
    "#457B9D",  # Blue
    "#2A9D8F",  # Teal
    "#E9C46A",  # Gold
    "#F4A261",  # Orange
    "#A855F7",  # Purple
]

METHOD_LABELS = {
    "ours": "Ours (COAST)",
    "uniform": "Uniform",
    "topk": "Frame-Top-k",
}

DATASET_LABELS = {
    "mevis": "MeViS",
    "youtubevos": "YouTube-VOS",
    "revos": "ReVOS",
}


# ---------------------------------------------------------------------------
# Stage1 artifact loading
# ---------------------------------------------------------------------------

def _artifact_name(sample_key: str) -> str:
    return sample_key.replace("/", "__") + ".json"


def load_stage1_artifact(run_dir: Path, sample_key: str) -> dict[str, Any]:
    """Load stage1 artifact JSON for a given sample key."""
    path = run_dir / "artifacts" / "stage1" / _artifact_name(sample_key)
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Frame path resolution (reads run_dir/samples.csv)
# ---------------------------------------------------------------------------

def _resolve_frame_dir(run_dir: Path, sample_key: str) -> Path | None:
    csv_path = run_dir / "samples.csv"
    if not csv_path.exists():
        return None
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("key") or "") == sample_key:
                frame_dir = str(row.get("frame_dir") or "")
                if frame_dir:
                    return Path(frame_dir).expanduser()
    return None


def _list_frame_files(frame_dir: Path) -> list[Path]:
    if not frame_dir.exists():
        return []
    paths = [
        p for p in frame_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _FRAME_SUFFIXES
    ]
    return sorted(paths)


# ---------------------------------------------------------------------------
# Clause helpers
# ---------------------------------------------------------------------------

def clause_short_label(structured_clause: dict[str, Any]) -> str:
    """Derive a compact clause label from MLLM structured_clauses output."""
    entity = str(structured_clause.get("target_entity", "")).strip()
    motion = str(structured_clause.get("motion", "")).strip()
    if entity and motion:
        return f"{entity} {motion}"
    if entity:
        return entity
    text = str(structured_clause.get("clause_text", "")).strip()
    return text[:30] + "..." if len(text) > 30 else text


def assign_frame_to_clause(
    selected_indices: list[int],
    scores: dict[str, dict[int, float]],
) -> dict[int, int]:
    """Map each selected frame to its argmax clause index."""
    assignment: dict[int, int] = {}
    clauses = list(scores.keys())
    if not clauses:
        return assignment
    for frame in selected_indices:
        best_clause = -1
        best_score = float("-inf")
        for ci, clause in enumerate(clauses):
            score = scores[clause].get(frame, float("-inf"))
            if score > best_score:
                best_score = score
                best_clause = ci
        assignment[frame] = best_clause
    return assignment


# ---------------------------------------------------------------------------
# Rendering one cell
# ---------------------------------------------------------------------------

def render_cell(
    ax,
    run_dir: Path,
    sample_key: str,
    clause_colors: list[str],
    max_thumbnails: int = 18,
) -> list[str]:
    """Draw a single cell: a timeline of frame thumbnails with selection highlights.

    Returns the list of clause labels for legend building.
    """
    stage1 = load_stage1_artifact(run_dir, sample_key)
    frame_indices: list[int] = stage1.get("frame_indices", [])
    selected: set[int] = set(stage1.get("selected_clip_indices", []))
    scores: dict[str, dict[int, float]] = stage1.get("scores", {})
    structured_clauses: list[dict[str, Any]] = stage1.get("structured_clauses", [])
    clauses: list[str] = stage1.get("clauses", [])

    if not frame_indices:
        ax.text(0.5, 0.5, "No frames", ha="center", va="center", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        return []

    assignment = assign_frame_to_clause(list(selected), scores)

    # Build clause legend labels (from MLLM if available)
    clause_labels: list[str] = []
    for sc in structured_clauses:
        clause_labels.append(clause_short_label(sc))
    if not clause_labels:
        clause_labels = [c[:35] for c in clauses]

    # Uniformly subsample frames for display
    n = len(frame_indices)
    if n <= max_thumbnails:
        display_indices = frame_indices
    else:
        display_indices = [frame_indices[int(i * (n - 1) / (max_thumbnails - 1))]
                           for i in range(max_thumbnails)]

    # Resolve actual frame paths
    frame_dir = _resolve_frame_dir(run_dir, sample_key)
    frame_paths = _list_frame_files(frame_dir) if frame_dir else []

    n_disp = len(display_indices)
    thumb_size = 0.85 / n_disp  # width per thumbnail in axes coords

    for i, f_idx in enumerate(display_indices):
        x_center = (i + 0.5) / n_disp
        half_w = thumb_size * 0.45

        # Try to load thumbnail
        img_loaded = False
        if f_idx < len(frame_paths):
            try:
                img = Image.open(frame_paths[f_idx])
                img = img.resize((40, 40), Image.LANCZOS)
                ax.imshow(
                    img,
                    extent=[x_center - half_w, x_center + half_w, 0.15, 0.85],
                    aspect="auto",
                    zorder=1,
                )
                img_loaded = True
            except Exception:
                pass

        if not img_loaded:
            # Gray placeholder
            ax.add_patch(
                Rectangle(
                    (x_center - half_w, 0.15), half_w * 2, 0.70,
                    fill=True, facecolor="#e0e0e0", edgecolor="#cccccc",
                    linewidth=0.3, zorder=1,
                )
            )

        # Highlight selected frame with clause-colored border
        if f_idx in selected:
            ci = assignment.get(f_idx, -1)
            color = clause_colors[ci % len(clause_colors)] if ci >= 0 else "#333333"
            ax.add_patch(
                Rectangle(
                    (x_center - half_w - 0.003, 0.12),
                    half_w * 2 + 0.006, 0.76,
                    fill=False, edgecolor=color, linewidth=2.2, zorder=3,
                )
            )
            # Small dot at bottom to make selection extra visible
            ax.plot(x_center, 0.07, "o", color=color, markersize=4, zorder=4,
                    markeredgecolor="white", markeredgewidth=0.5)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return clause_labels


# ---------------------------------------------------------------------------
# Main figure builder
# ---------------------------------------------------------------------------

def render_figure(
    run_dirs: dict[str, dict[str, Path]],
    sample_keys: dict[str, str],
    output_path: Path,
) -> None:
    datasets = ["mevis", "youtubevos", "revos"]
    methods = ["ours", "uniform", "topk"]

    fig, axes = plt.subplots(3, 3, figsize=(22, 12))
    fig.suptitle(
        "Keyframe Selection Comparison: COAST vs Uniform vs Frame-Top-k",
        fontsize=14, fontweight="bold", y=0.995,
    )

    all_labels: dict[str, list[str]] = {}

    for row, dataset in enumerate(datasets):
        sk = sample_keys.get(dataset, "")
        row_labels: list[str] = []

        if not sk:
            for col in range(3):
                ax = axes[row][col]
                ax.text(0.5, 0.5, "No sample", ha="center", va="center", fontsize=10, color="gray")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.axis("off")
                if row == 0:
                    ax.set_title(METHOD_LABELS.get(methods[col], methods[col]),
                                 fontsize=11, fontweight="bold", pad=4)
            axes[row][0].set_ylabel(
                DATASET_LABELS.get(dataset, dataset),
                fontsize=12, fontweight="bold", rotation=90, labelpad=24,
            )
            continue

        for col, method in enumerate(methods):
            ax = axes[row][col]
            run_dir = run_dirs[dataset][method]
            cell_labels = render_cell(ax, run_dir, sk, CLAUSE_COLORS)
            if cell_labels:
                row_labels = cell_labels

            if row == 0:
                ax.set_title(
                    METHOD_LABELS.get(method, method),
                    fontsize=11, fontweight="bold", pad=4,
                )

        axes[row][0].set_ylabel(
            DATASET_LABELS.get(dataset, dataset),
            fontsize=12, fontweight="bold", rotation=90, labelpad=24,
        )

        if row_labels:
            all_labels[dataset] = row_labels

    # Shared legend
    _add_shared_legend(fig, all_labels)

    plt.tight_layout(rect=[0.02, 0.06, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def _add_shared_legend(
    fig: plt.Figure, all_labels: dict[str, list[str]]
) -> None:
    # Flatten and deduplicate
    seen: dict[str, int] = {}
    for labels in all_labels.values():
        for label in labels:
            if label and label not in seen:
                seen[label] = len(seen)

    if not seen:
        return

    handles = []
    for text, ci in seen.items():
        color = CLAUSE_COLORS[ci % len(CLAUSE_COLORS)]
        handles.append(
            plt.Line2D(
                [0], [0], marker="s", color="w", markerfacecolor=color,
                markersize=10, label=f"C{ci + 1}: {text}",
            )
        )

    fig.legend(
        handles=handles, loc="lower center", ncol=min(3, len(handles)),
        fontsize=7.5, frameon=True, title="Clauses", title_fontsize=8.5,
    )


# ---------------------------------------------------------------------------
# Candidate sample selection helpers
# ---------------------------------------------------------------------------

def find_candidates(
    run_dir: Path, min_clauses: int = 1, min_frames: int = 10
) -> list[dict[str, Any]]:
    stage1_dir = run_dir / "artifacts" / "stage1"
    if not stage1_dir.exists():
        return []

    results: list[dict[str, Any]] = []
    for fp in sorted(stage1_dir.glob("*.json")):
        try:
            payload = json.loads(fp.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        n_clauses = len(payload.get("clauses", []))
        n_frames = len(payload.get("frame_indices", []))
        if n_clauses >= min_clauses and n_frames >= min_frames:
            results.append({
                "sample_key": payload.get("sample_key", ""),
                "n_clauses": n_clauses,
                "n_frames": n_frames,
                "n_selected": len(payload.get("selected_clip_indices", [])),
                "clauses": payload.get("clauses", []),
            })
    results.sort(key=lambda x: (-x["n_clauses"], -x["n_frames"]))
    return results


def selection_divergence(method_dirs: dict[str, Path], sample_key: str) -> float:
    """Average pairwise Jaccard distance of selected frame sets across methods."""
    selections: list[set[int]] = []
    for run_dir in method_dirs.values():
        try:
            art = load_stage1_artifact(run_dir, sample_key)
            selections.append(set(art.get("selected_clip_indices", [])))
        except Exception:
            return 0.0

    if len(selections) < 2:
        return 0.0
    dists = []
    for i in range(len(selections)):
        for j in range(i + 1, len(selections)):
            a, b = selections[i], selections[j]
            union = len(a | b)
            jaccard = len(a & b) / union if union > 0 else 1.0
            dists.append(1.0 - jaccard)
    return sum(dists) / len(dists)


def auto_select_samples(
    run_dirs: dict[str, dict[str, Path]], top_n: int = 20
) -> dict[str, str]:
    """Pick one representative sample per dataset automatically."""
    selected: dict[str, str] = {}
    for dataset, methods in run_dirs.items():
        ours = methods["ours"]
        candidates = find_candidates(ours)
        if not candidates:
            # Fallback: pick any sample with at least 5 frames
            candidates = find_candidates(ours, min_clauses=1, min_frames=5)
        if not candidates:
            # Last resort: pick the first artifact
            stage1_dir = ours / "artifacts" / "stage1"
            first = next(stage1_dir.glob("*.json"), None)
            if first:
                sk = first.stem.replace("__", "/")
                candidates = [{"sample_key": sk, "n_clauses": 1, "n_frames": 0, "n_selected": 0, "clauses": []}]
        if not candidates:
            print(f"[{dataset}] no candidates at all", file=sys.stderr)
            selected[dataset] = ""
            continue

        scored = []
        for c in candidates[:top_n]:
            div = selection_divergence(methods, c["sample_key"])
            scored.append((div, c))
        scored.sort(key=lambda x: -x[0])
        best = scored[0][1]
        selected[dataset] = best["sample_key"]
        print(
            f"[{dataset}] selected {best['sample_key']}  "
            f"div={scored[0][0]:.3f}  "
            f"clauses={best['n_clauses']}  frames={best['n_frames']}"
        )
    return selected


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Three-dataset keyframe comparison visualization"
    )
    parser.add_argument(
        "--output", default="paperFigures/fig_keyframe_compare.pdf",
        help="Output PDF path",
    )

    for ds in ["mevis", "ytvos", "revos"]:
        for m in ["ours", "uniform", "topk"]:
            parser.add_argument(f"--{ds}-{m}", required=True)

    parser.add_argument("--mevis-sample", default=None)
    parser.add_argument("--ytvos-sample", default=None)
    parser.add_argument("--revos-sample", default=None)
    parser.add_argument(
        "--auto-select", action="store_true",
        help="Auto-select representative samples",
    )

    args = parser.parse_args()

    run_dirs: dict[str, dict[str, Path]] = {}
    for ds in ["mevis", "youtubevos", "revos"]:
        ds_key = {"youtubevos": "ytvos"}.get(ds, ds)
        run_dirs[ds] = {
            "ours": Path(getattr(args, f"{ds_key}_ours")),
            "uniform": Path(getattr(args, f"{ds_key}_uniform")),
            "topk": Path(getattr(args, f"{ds_key}_topk")),
        }

    if args.auto_select:
        sample_keys = auto_select_samples(run_dirs)
        missing = [ds for ds in ["mevis", "youtubevos", "revos"] if not sample_keys.get(ds)]
        if missing:
            print(f"Warning: no samples selected for {missing}, these rows will be empty", file=sys.stderr)
            for ds in missing:
                sample_keys.setdefault(ds, "")
    else:
        sample_keys = {
            "mevis": args.mevis_sample,
            "youtubevos": args.ytvos_sample,
            "revos": args.revos_sample,
        }
        missing = [k for k, v in sample_keys.items() if not v]
        if missing:
            parser.error(f"Missing --<dataset>-sample for: {missing}")

    render_figure(run_dirs, sample_keys, Path(args.output))


if __name__ == "__main__":
    main()
