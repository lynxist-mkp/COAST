# Contributing to COAST

## Development Setup

```bash
# Clone and set up CPU-safe dev environment
git clone https://github.com/<org>/COAST.git
cd COAST
uv sync --group dev

# Verify the environment
uv run coast doctor --mock
uv run pytest
```

For GPU development, run `UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh` to install
torch, vllm, transformers, and FlashAttention. See [docs/setup.md](docs/setup.md) for details.

## Running Tests

All tests are CPU-safe. Run the full suite:

```bash
uv run pytest
```

Run a single test file:

```bash
uv run pytest tests/test_config.py
```

## Before Submitting a Pull Request

1. Run the full test suite and ensure all tests pass
2. If you added a new feature, add corresponding tests
3. Ensure no hardcoded absolute paths are committed (use environment variables and template paths)
4. For new segmentation/scoring backends, follow the guides in `docs/adding_backend.md`

## Code Style

- Prefer type annotations for public functions
- Use `logging` for debug output in library code (not `print()`)
- CLI-facing output can use `print()` directly

## Reporting Issues

Please use the GitHub issue tracker and include:

- COAST version (`uv run coast doctor`)
- Python version (`python --version`)
- GPU model and CUDA version (if applicable)
- Steps to reproduce

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
