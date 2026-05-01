# COAST

COAST 是新的 RefVOS 主仓库。`US-TSG`(/mnt/csip-500/share/fuyijun/US-TSG) 是弃用仓库；COAST 继承其中已经被证明有价值的基础能力和基础功能，并按新仓库的边界继续清理、重构和扩展。它保留可复现的实验核心、带类型的实验配置、统一的数据集样本和稳定的运行输出，同时不再继承旧仓库的历史脚本堆积和本地路径约定。

当前稳定论文主线：`paper/mevis_v1_main`，对应 `coast_paper61_7` method，已验证链路可以概括为：

```text
MLLM chunker + LongCLIP/QFrame + WindowTop-k + score-aware clip sampling + Sa2VA + SAM2
```

控制/稳定对照配置是 `coast_stable_uniform`。它保留相同的 Stage1 选窗逻辑，但把 `clip_sampling` 固定为 `uniform`，用于和论文主线做 cost-matched 对照。README 只把已经验证过、可以直接依赖的主线写成事实。关于已继承能力、未继承能力和后续重构路线，见：

- [`docs/progress.md`](docs/progress.md)
- [`docs/coast_inheritance_roadmap.md`](docs/coast_inheritance_roadmap.md)

## 环境设置

核心安装对 CPU 安全，并将 GPU 相关包排除在基础环境之外：

```bash
uv sync --group dev
```

GPU 实验应使用脚本化的 uv 流程。它会让 uv 根据已安装驱动选择 PyTorch CUDA 后端，并通过官方预编译路径安装 vLLM。

```bash
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh
```

`scripts/env/sync_gpu.sh` 会安装一个与官方 wheel 兼容的 GPU 版本窗口：`torch>=2.7,<2.9`、`torchvision>=0.22,<0.24`、`ftfy>=6.3`、`pillow>=10`、`setuptools<81`，以及 `vllm>=0.10,<0.11`，并通过 `uv pip --torch-backend=auto` 执行。这个上界不是针对某一种 GPU 架构的锁定，它们只是把环境限制在 Dao-AILab 官方 FlashAttention v2.8.3 wheel 矩阵内。`ftfy` 和 `setuptools<81` 用于满足 Long-CLIP 的 tokenizer/runtime 导入要求。如果当前 torch/CUDA/Python/ABI 组合没有可用的预编译 wheel，脚本会直接失败，而不会悄悄从源码编译。

脚本默认将 `UV_CACHE_DIR` 设为 `/mnt/csip-500/share/fuyijun/.uv-cache/`，这样大型 GPU wheel 不会占满家目录文件系统。

COAST 不提交本地绝对路径。请通过环境变量设置路径：

```bash
export COAST_DATA_ROOT=/path/to/momentSegSa2Va/data
export COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope
export COAST_OUTPUT_ROOT=/path/to/coast/runs
export COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP
```

`COAST_DATA_ROOT` 也可以直接指向 `.../data/video_datas`；COAST 会在内部把它规范化为父级数据目录。

然后检查机器环境：

```bash
uv run coast doctor
uv run coast doctor --strict-gpu
```

`--strict-gpu` 会把 `nvidia-smi`、CUDA 版 `torch`、`torchvision`、`vllm`、`flash_attn`、`ftfy`、`pillow`、`setuptools`、`transformers`、`qwen_vl_utils`、`hydra` 和 `omegaconf` 视为一组完整的 GPU 运行时栈检查项。它失败时表示这台机器还不能按 COAST 的 GPU 路径直接运行。

CPU 安全的 CI 检查：

```bash
uv run coast doctor --mock
```

## 项目状态

持续的进展、继承边界和后续路线位于：

- [`docs/progress.md`](docs/progress.md)
- [`docs/coast_inheritance_roadmap.md`](docs/coast_inheritance_roadmap.md)

在继续长时间实验工作或恢复新的编码会话之前，请先阅读它们。

## 主要命令

```bash
uv run coast run --experiment paper/mevis_v1_main --dry-run
uv run coast run --method coast_paper61_7 --dataset mevis --split valid_u --dry-run
uv run coast sweep --sweep configs/sweeps/window_sampling.yaml --dry-run
uv run coast export-keys --dataset mevis --split valid_u --out keys/mevis_v1.txt
uv run coast analyze --runs runs/paper_final/*
```

非 dry-run 执行会按所选 stage 运行；当前主干已经进入可运行的 Stage2 基线。`paper/mevis_v1_main` 可以通过 `--stage stage2 --scoring-mode qframe --backend sa2va` 跑通 MLLM chunker、QFrame/LongCLIP、Sa2VA clip masks、SAM2 propagation 和 MeViS 评估。`stage1` 仍保留用于规划和冒烟，`fake` 和 `from-json` 仍然是轻量级打分器模式；`qframe` 会从 `COAST_LONGCLIP_ROOT` 和 ModelScope 的 `longclip_l` 检查点按需加载 LongCLIP，`mllm_chunker` 默认使用 ModelScope 注册表中的 `qwen3_vl_4b_instruct`。

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --run-id smoke
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --scoring-mode from-json --scores-file scores.json
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --scoring-mode qframe --run-id qframe_smoke
```

## COAST Web

推荐本机访问方式：

```bash
uv run coast web --host 127.0.0.1 --port 8123
```

CLI 默认仍然是 `0.0.0.0:8123`，但单机使用时更推荐显式绑定 `127.0.0.1`。

当前 Web 的定位是“只读的 run observability + 可写的 review metadata”。主要页面包括：

- `Runs`
- `Run Detail`
- `Failures`
- `Compare`
- `Reviews`
- `Sample Review`

当前已支持的 CSV 导出包括：

- `Run Detail` summary CSV
- `Compare` CSV
- `Reviews` CSV
- `Failures` CSV

更具体的启动、缓存、review data 和页面说明见 [`docs/setup.md`](docs/setup.md)；Web 页面与能力边界见 [`docs/web/web_prd.md`](docs/web/web_prd.md)。

## 输出结构

```text
runs/<experiment>/<run_id>/
  config.resolved.yaml
  selected_keys.txt
  state.json
  metrics.jsonl
  summary.json
  samples.csv
  logs/run.log
  artifacts/
```
