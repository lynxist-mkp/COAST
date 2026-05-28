# 环境设置

COAST 将仅 CPU 安全的项目依赖与 GPU 运行时栈分开。

```bash
uv sync --group dev
```

进行 GPU 实验时，请使用脚本化的 uv 流程：

```bash
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh
```

这会安装当前与官方 wheel 兼容的 GPU 版本窗口：`torch>=2.7,<2.9`、`torchvision>=0.22,<0.24`、`ftfy>=6.3`、`pillow>=10`、`setuptools<81`，以及 `vllm>=0.10,<0.11`，并通过 `uv pip --torch-backend=auto` 执行。这些上界是为了让 COAST 保持在 Dao-AILab 官方 FlashAttention v2.8.3 wheel 矩阵内，并不绑定某一种 GPU 架构。`ftfy` 和 `setuptools<81` 用于满足 Long-CLIP 的 tokenizer/runtime 导入要求。FlashAttention 会从匹配的官方 GitHub release wheel 单独安装，COAST 不会悄悄从源码编译它。如需覆盖 uv 的后端选择，请设置 `UV_TORCH_BACKEND=cu128`、`cu129` 或 `cu130`。

脚本默认将 `UV_CACHE_DIR` 设为 `/path/to/.uv-cache/`。只有在你想把大型 GPU wheel 缓存放到别处时才覆盖它。

只在调试时设置 `COAST_SKIP_FLASH_ATTN=1`。`coast doctor --strict-gpu` 会把这视为不完整的性能环境，并把它当作完整 GPU 运行时栈验证的一部分。

必需的本地路径：

```bash
export COAST_DATA_ROOT=/path/to/momentSegSa2Va/data
export COAST_MODEL_ROOT=/path/to/AI-ModelScope
export COAST_OUTPUT_ROOT=/path/to/coast/runs
export COAST_LONGCLIP_ROOT=/path/to/Long-CLIP
```

`COAST_DATA_ROOT` 可以指向 `momentSegSa2Va/data`，也可以直接指向 `momentSegSa2Va/data/video_datas`；COAST 会把后者规范化。

Stage2 运行默认使用全局缓存。如果你想把缓存放到 `COAST_OUTPUT_ROOT` 之外，请设置 `COAST_CACHE_ROOT`；否则 COAST 会使用 `${COAST_OUTPUT_ROOT}/cache`。正常的 `coast run` 命令就足以恢复或复用缓存的中间结果。

请把 `configs/local.example.yaml` 当作机器本地设置的模板。不要提交 `configs/local.yaml`。

严格 GPU 验证：

```bash
uv run coast doctor --strict-gpu
```

这条命令会检查 `nvidia-smi`、CUDA 版 `torch`、`torchvision`、`vllm`、`flash_attn`、`ftfy`、`pillow`、`setuptools`、`transformers`、`qwen_vl_utils`、`hydra` 和 `omegaconf` 是否都可用。

当前的 ModelScope 注册表是 `configs/models/modelscope.yaml`。它期望在 `COAST_MODEL_ROOT` 下提供以下本地资源：

- `ByteDance/Sa2VA-Qwen3-VL-4B`
- `Qwen/Qwen3-VL-4B-Instruct`
- `BeichenZhang/LongCLIP-L/longclip-L.pt`
- `facebook/sam2-hiera-large/sam2_hiera_large.pt`
- `facebook/sam_vit_h_4b8939.pth`
- `openai/clip-vit-large-patch14`
- 可选的 LISA 和 Chat-UniVi 模型目录

## 外部 Backend 仓库

`lisa` 和 `referdino` backend 需要外部 Git 仓库：

- **ReferDINO**：`../ReferDINO`（相对于 COAST 项目根），需要 `.venv/`、`tools/predict_clip.py`、`ckpt/`、`pretrained/`。RTX 5090 环境需升级 PyTorch 到 cu129 并重编译 MSDA 扩展，详见 [docs/adding_backend.md](adding_backend.md)。
- **LISA**：`../LISA`，需要 `.venv/`、`tools/predict_clip_worker.py`。

使用 `uv run coast doctor --backend <name>` 检查外部仓库状态。

## COAST Web

推荐本机单用户启动方式：

```bash
uv run coast web --host 127.0.0.1 --port 8123
```

`coast web` 的 CLI 默认仍然是 `--host 0.0.0.0 --port 8123`。如果只是本机使用，更推荐显式绑定 `127.0.0.1`。

## 默认索引根与缓存

- 如果没有显式设置 `COAST_OUTPUT_ROOT`，Web 默认索引 `/path/to/coast-runs`
- snapshot cache 位于 Web 本地 cache root：`${XDG_CACHE_HOME:-~/.cache}/coast/web`
- review data 位于 `${XDG_CACHE_HOME:-~/.cache}/coast/web/app-data/reviews.sqlite3`
- run artifacts 在 Web 中保持只读，不会写回 run 目录

## 当前页面

- `Runs`：全局 runs 列表
- `Run Detail`：单个 run 的摘要、失败和样例入口
- `Failures`：跨 runs 的失败记录列表和筛选
- `Compare`：2 个及以上 runs 的并排对比
- `Reviews`：全局审查列表和队列视图
- `Sample Review`：单样例工作台，负责查看产物和完整编辑 review metadata

`Reviews` 是全局审查列表；`Sample Review` 是单样例工作台。这两个页面不是同义入口。

## 当前可写能力

- `/sample-review` 提供完整 review form
- `/reviews` 提供 lightweight inline quick actions，只覆盖 `review_status`、`bookmarked`、`queued_for_review`
- `tags` 和 `note` 仍然只在 `/sample-review` 编辑

## 当前导出能力

当前仅支持 `CSV` 导出，已覆盖 4 条链路：

- `Run Detail` summary CSV
- `Compare` CSV
- `Reviews` CSV
- `Failures` CSV

## 最小验证步骤

1. 启动服务：

   ```bash
   uv run coast web --host 127.0.0.1 --port 8123
   ```

2. 打开 `http://127.0.0.1:8123/runs`
3. 进入 `/reviews`
4. 确认页面存在 CSV export 入口，并且可以下钻到 `Sample Review`
