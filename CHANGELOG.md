# Changelog

All notable changes to COAST will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - unreleased

### Added

- Initial open-source release
- Two-stage RefVOS pipeline: MLLM chunker → scoring → window selection → segmentation
- Multiple scoring backends: LongCLIP (QFrame), OpenAI CLIP, SigLIP, BLIP2
- Sa2VA and SAM2 segmentation backends
- GPU-batched cross-sample scoring with automatic memory management
- Multi-process parallel SAM2 and Sa2VA inference
- Incremental fingerprint-based caching system
- YAML-based layered configuration system
- Experiment registry with sweep support
- Web UI for run monitoring and review
- CPU-safe test suite (no GPU required)
