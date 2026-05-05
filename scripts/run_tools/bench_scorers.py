"""Benchmark Stage1 scoring for all four experiments on one sample."""
import os, sys, time
from pathlib import Path

sys.path.insert(0, "src")
os.environ["COAST_DATA_ROOT"] = "/mnt/csip-500/share/fuyijun/momentSegSa2Va/data"
os.environ["COAST_MODEL_ROOT"] = "/mnt/csip-500/share/fuyijun/AI-ModelScope"
os.environ["COAST_OUTPUT_ROOT"] = "/mnt/csip-500/share/fuyijun/COAST/runs"
os.environ["COAST_LONGCLIP_ROOT"] = "/mnt/csip-500/share/fuyijun/Long-CLIP"

from coast.config import load_resolved_config
from coast.datasets import collect_samples, sample_key
from coast.methods.mosaic import select_sampled_positions
from coast.methods.chunking import chunk_expression
import torch

# Use mevis_v2_main config as base (loads method, dataset, models)
cfg = load_resolved_config(experiment="paper/mevis_v2_main", project_root=Path("."))
samples = collect_samples(cfg.dataset.name, cfg.paths.data_root, cfg.dataset.split)
sample = None
for s in samples:
    if s.video == "d56a6ec78cfa" and s.exp_id == "0":
        sample = s
        break
if sample is None:
    sample = samples[0]

print(f"Sample: {sample_key(sample)}")
print(f"Sentence: {sample.sentence}")
print(f"Frames: {len(sample.frame_names)}")

frame_indices = select_sampled_positions(len(sample.frame_names), cfg.method.tsg_stride, cfg.method.tsg_max_samples)
print(f"Sampled frames: {len(frame_indices)}")
N_SAMPLES = 869
print()

# ---------- 1. COAST (LongCLIP + rule-based clauses) ----------
print("=== COAST (LongCLIP) ===")
from coast.scoring.qframe import QFrameScorer, resolve_longclip_root

clauses_coast = chunk_expression(sample.sentence, force_single_clause=False)
print(f"  Clauses: {clauses_coast}")

longclip_spec = cfg.models.get("longclip_l")
checkpoint = Path(os.environ["COAST_MODEL_ROOT"]) / "BeichenZhang/LongCLIP-L/longclip-L.pt"
scorer = QFrameScorer(
    method=cfg.method,
    longclip_root=resolve_longclip_root(None),
    checkpoint=checkpoint,
)
# warmup
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_coast, frame_indices=frame_indices)

if torch.cuda.is_available():
    torch.cuda.synchronize()
t0 = time.perf_counter()
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_coast, frame_indices=frame_indices)
if torch.cuda.is_available():
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
gpu_h = elapsed * N_SAMPLES / 3600
print(f"  {len(clauses_coast)} clauses × {len(frame_indices)} frames × {N_SAMPLES} samples = {elapsed*N_SAMPLES:.0f}s = {gpu_h:.2f} GPU hours")

# ---------- 2. CLIP ----------
print("\n=== CLIP ===")
from coast.scoring.clip import CLIPScorer
clauses_simple = [sample.sentence]
model_path = Path(os.environ["COAST_MODEL_ROOT"]) / "openai/clip-vit-large-patch14"
scorer = CLIPScorer(model_path=model_path)
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_simple, frame_indices=frame_indices)
if torch.cuda.is_available():
    torch.cuda.synchronize()
t0 = time.perf_counter()
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_simple, frame_indices=frame_indices)
if torch.cuda.is_available():
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
gpu_h = elapsed * N_SAMPLES / 3600
print(f"  1 clause × {len(frame_indices)} frames × {N_SAMPLES} samples = {elapsed*N_SAMPLES:.0f}s = {gpu_h:.2f} GPU hours")
scorer.release()
del scorer
torch.cuda.empty_cache()

# ---------- 3. SigLIP ----------
print("\n=== SigLIP ===")
from coast.scoring.siglip import SigLIPScorer
model_path = Path(os.environ["COAST_MODEL_ROOT"]) / "google/siglip-so400m-patch14-384"
scorer = SigLIPScorer(model_path=model_path)
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_simple, frame_indices=frame_indices)
if torch.cuda.is_available():
    torch.cuda.synchronize()
t0 = time.perf_counter()
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_simple, frame_indices=frame_indices)
if torch.cuda.is_available():
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
gpu_h = elapsed * N_SAMPLES / 3600
print(f"  1 clause × {len(frame_indices)} frames × {N_SAMPLES} samples = {elapsed*N_SAMPLES:.0f}s = {gpu_h:.2f} GPU hours")
scorer.release()
del scorer
torch.cuda.empty_cache()

# ---------- 4. BLIP2 ----------
print("\n=== BLIP2 ===")
from coast.scoring.blip2 import BLIP2Scorer
model_path = Path(os.environ["COAST_MODEL_ROOT"]) / "Salesforce/blip2-opt-2.7b"
scorer = BLIP2Scorer(model_path=model_path)
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_simple, frame_indices=frame_indices)
if torch.cuda.is_available():
    torch.cuda.synchronize()
t0 = time.perf_counter()
_ = scorer.score_sample_entry(sample=sample, clauses=clauses_simple, frame_indices=frame_indices)
if torch.cuda.is_available():
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
gpu_h = elapsed * N_SAMPLES / 3600
print(f"  1 clause × {len(frame_indices)} frames × {N_SAMPLES} samples = {elapsed*N_SAMPLES:.0f}s = {gpu_h:.2f} GPU hours")
scorer.release()
del scorer
torch.cuda.empty_cache()

print("\nDone.")
