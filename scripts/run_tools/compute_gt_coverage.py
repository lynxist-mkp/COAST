"""Compute GT coverage from stage1 results + GT masks."""
import json, os, pickle, sys
from pathlib import Path

sys.path.insert(0, "src")
os.environ["COAST_DATA_ROOT"] = "/mnt/csip-500/share/fuyijun/momentSegSa2Va/data"
os.environ["COAST_MODEL_ROOT"] = "/mnt/csip-500/share/fuyijun/AI-ModelScope"
os.environ["COAST_OUTPUT_ROOT"] = "/mnt/csip-500/share/fuyijun/COAST/runs"

from coast.datasets import collect_samples

data_root = Path(os.environ["COAST_DATA_ROOT"])
samples = collect_samples("mevis", data_root, "valid_u")

# Build sample_key -> sample (with anno_ids) mapping
sample_map = {}
for s in samples:
    from coast.datasets import sample_key
    sample_map[sample_key(s)] = s

# Load mask_dict
mask_dir = data_root / "video_datas" / "mevis" / "valid_u"
if (mask_dir / "mask_dict.pkl").exists():
    mask_dict = pickle.loads((mask_dir / "mask_dict.pkl").read_bytes())
elif (mask_dir / "mask_dict.json").exists():
    mask_dict = json.loads((mask_dir / "mask_dict.json").read_text())
else:
    raise FileNotFoundError(f"No mask_dict found in {mask_dir}")

# For each anno_id, mask_dict[anno_id] is a list of RLE dicts (one per frame)
# GT-positive frame = frame where RLE has non-empty 'counts'

RUNS = {
    "COAST": Path("/mnt/csip-500/share/fuyijun/COAST/runs/paper_mevis_v2_main/paper_mevis_v2_main"),
    "CLIP": Path("/mnt/csip-500/share/fuyijun/COAST/runs/paper_mevis_v2_clip/paper_scorer_clip_mevis_v2"),
    "SigLIP": Path("/mnt/csip-500/share/fuyijun/COAST/runs/paper_mevis_v2_siglip/paper_scorer_siglip_mevis_v2"),
    "BLIP2": Path("/mnt/csip-500/share/fuyijun/COAST/runs/paper_mevis_v2_blip2/paper_scorer_blip2_mevis_v2"),
}

for name, run_dir in RUNS.items():
    stage1_dir = run_dir / "artifacts" / "stage1"
    if not stage1_dir.exists():
        print(f"{name}: no stage1 dir")
        continue

    window_coverages = []
    frame_coverages = []
    missing = 0
    no_gt = 0
    for sf in sorted(stage1_dir.glob("*.json")):
        stem = sf.stem
        parts = stem.split("__")
        if len(parts) != 3:
            continue
        key = f"{parts[0]}/{parts[1]}/{parts[2]}"

        sample = sample_map.get(key)
        if sample is None or not sample.anno_ids:
            missing += 1
            continue

        stage1 = json.loads(sf.read_text())
        clip_indices = set(stage1.get("selected_clip_indices", []))
        windows = stage1.get("candidate_windows", [])
        window_frames: set[int] = set()
        for w in windows:
            window_frames.update(int(f) for f in w)

        # Find GT-positive frames for this sample
        gt_positive: set[int] = set()
        for anno_id in sample.anno_ids:
            seq = mask_dict.get(anno_id) or mask_dict.get(str(anno_id)) or mask_dict.get(int(anno_id))
            if seq is None:
                continue
            for frame_idx, rle in enumerate(seq):
                if isinstance(rle, dict) and rle.get("counts"):
                    if isinstance(rle["counts"], str) and rle["counts"]:
                        gt_positive.add(frame_idx)
                    elif isinstance(rle["counts"], list) and any(c > 0 for c in rle["counts"]):
                        gt_positive.add(frame_idx)

        if not gt_positive:
            no_gt += 1
            continue

        if window_frames:
            window_coverages.append(len(gt_positive & window_frames) / len(gt_positive))
        frame_coverages.append(len(gt_positive & clip_indices) / len(gt_positive))

    w = sum(window_coverages) / len(window_coverages) * 100 if window_coverages else 0
    f = sum(frame_coverages) / len(frame_coverages) * 100 if frame_coverages else 0
    print(f"{name}:  window_coverage={w:.2f}%  frame_coverage={f:.2f}%  (n={len(frame_coverages)}, missing={missing}, no_gt={no_gt})")
