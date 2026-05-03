# 标准主线配置 (Standard Baseline Configuration)

> 本文档声明 US-TSG 项目的标准主线（baseline）实验配置。
> 该配置在 **MeViS V1 valid_u** (793 样本子集) 上取得 **J&F = 61.70**，
> 在完整 **MeViS V2 valid_u** (869 样本) 上取得 **J&F = 59.37**。

---

## 实验标签

```
paper_final_mevis_valid_u_base_qframe_wtopk_score_mg2
```

---

## 完整 CLI 命令

```bash
PYTHONPATH=./src uv run python -m us_tsg.cli.random_refvos \
  --dataset-root /mnt/csip-111/linkslinks@duck.com/momentSegSa2Va/data \
  --datasets mevis \
  --split valid_u \
  --model-path /mnt/csip-111/linkslinks@duck.com/AI-ModelScope/ByteDance/Sa2VA-Qwen3-VL-4B \
  --output-dir-base /mnt/csip-111/linkslinks@duck.com/tmp/sa2va_vis/paper_suite \
  --app-export-root /mnt/csip-111/linkslinks@duck.com/visualize-app/runs/paper_suite \
  --torch-dtype float16 \
  --seed 1919810114514 \
  --run-tag paper_final_mevis_valid_u_base_qframe_wtopk_score_mg2 \
  --eval-metrics \
  --skip-baseline \
  --longclip-root /mnt/csip-111/linkslinks@duck.com/Long-CLIP \
  --longclip-checkpoint /mnt/csip-111/linkslinks@duck.com/AI-ModelScope/BeichenZhang/LongCLIP-L/longclip-L.pt \
  --mllm-model-path /mnt/csip-111/linkslinks@duck.com/AI-ModelScope/Qwen/Qwen3-VL-4B-Instruct \
  --mllm-torch-dtype auto \
  --mllm-device-map auto \
  --mllm-max-new-tokens 256 \
  --mllm-attn-impl flash_attention_2 \
  --mllm-chunker-batch-size 4 \
  --resize-long-edge 960 \
  --frame-scorer qframe \
  --qframe-interp \
  --no-qframe-use-gumbel \
  --tsg-stride 4 \
  --tsg-max-samples 60 \
  --tsg-mosaic-size 1 \
  --tsg-mosaic-mode center \
  --tsg-mosaic-radius 4 \
  --top-k-windows 8 \
  --window-radius 4 \
  --window-select window_topk \
  --window-agg-radius 4 \
  --window-agg mean \
  --window-kernel uniform \
  --window-nms-radius 4 \
  --multi-window-group \
  --max-windows-per-clause 3 \
  --max-window-groups 64 \
  --clip-frame-count 5 \
  --clip-sampling score \
  --clip-sampling-min-gap 2 \
  --max-windows-to-eval 12 \
  --order-penalty 0.3 \
  --use-mllm-chunker \
  --sam2-config ./src/third_parts/sam2/sam2_configs/sam2_hiera_l.yaml \
  --sam2-checkpoint /mnt/csip-111/linkslinks@duck.com/AI-ModelScope/facebook/sam2-hiera-large/sam2_hiera_large.pt
```

> **注意**: 使用 `--selected-keys-file` 指定 V1 子集键文件时只跑 793 个样本；
> 不加该参数且 `--sample-ratio 1` 时跑完整 869 样本集 (V2)。

---

## 参数分类解读

### 1. 环境与基础参数

| 参数 | 值 | 说明 |
|---|---|---|
| `--torch-dtype` | `float16` | 半精度推理 |
| `--seed` | `1919810114514` | 随机种子 |
| `--resize-long-edge` | `960` | 帧长边 resize 尺寸 |
| `--eval-metrics` | (启用) | 计算 J&F 指标 |
| `--skip-baseline` | (启用) | 跳过完整视频基线（仅跑两阶段） |

### 2. Stage1 帧评分器 — Q-Frame / Long-CLIP

采用 Long-CLIP 作为图像-文本对齐 backbone，Q-Frame 机制进行帧级相关性评分。

| 参数 | 值 | 说明 |
|---|---|---|
| `--frame-scorer` | `qframe` | 评分器类型 |
| `--qframe-interp` | 启用 | 开启帧间插值增强分数连续性 |
| `--no-qframe-use-gumbel` | 启用 | 不使用 Gumbel 采样 |
| *(qframe_query_aware)* | off | 不启用 query-aware 模式 |
| *(qframe_multi_res)* | off | 不启用多分辨率模式 |

### 3. TSG (Temporal Sparse Grid) / 马赛克采样

控制 Stage1 稀疏帧采样方式。

| 参数 | 值 | 说明 |
|---|---|---|
| `--tsg-stride` | `4` | 每隔 4 帧采样一帧作为候选 |
| `--tsg-max-samples` | `60` | 最大候选帧数 |
| `--tsg-mosaic-size` | `1` | 马赛克尺寸=1（单帧，无多图拼接） |
| `--tsg-mosaic-mode` | `center` | 马赛克居中裁剪 |
| `--tsg-mosaic-radius` | `4` | 马赛克半径 4 |

### 4. 候选窗口选择 (Window Selection)

根据帧分数选择时序候选窗口。

| 参数 | 值 | 说明 |
|---|---|---|
| `--window-select` | `window_topk` | Top-K 窗口选择策略 |
| `--top-k-windows` | `8` | 保留 top-K 个窗口 |
| `--window-radius` | `4` | 窗口半径 4（窗口长度 = 2×radius+1 = 9 帧） |
| `--window-agg` | `mean` | 窗口内帧分数取均值 |
| `--window-agg-radius` | `4` | 聚合半径 4 |
| `--window-kernel` | `uniform` | 均匀核 |
| `--window-nms-radius` | `4` | NMS 去重半径 4 |
| `--multi-window-group` | 启用 | 启用多窗口分组（按子句分组） |
| `--max-windows-per-clause` | `3` | 每个子句最多选 3 个窗口 |
| `--max-window-groups` | `64` | 最多 64 个窗口组 |
| `--max-windows-to-eval` | `12` | 实际评估的窗口上限 |
| `--order-penalty` | `0.3` | 顺序惩罚系数 |

### 5. 剪辑采样 (Clip / Frame Budget)

从候选窗口中选择帧送入 Stage2 分割。

| 参数 | 值 | 说明 |
|---|---|---|
| `--clip-frame-count` | `5` | 每个 clip 采 5 帧 (B=5) |
| `--clip-sampling` | `score` | 分数感知采样（集中在高分段） |
| `--clip-sampling-min-gap` | `2` | 采样帧之间最小间隔 2 帧 (g=2) |

### 6. MLLM 分块器 (Expression Chunking)

将视频描述表达式自动拆分为有序子句。

| 参数 | 值 | 说明 |
|---|---|---|
| `--use-mllm-chunker` | 启用 | 启用 MLLM 分块 |
| `--mllm-chunker-batch-size` | `4` | 分块批大小 |
| `--mllm-model-path` | Qwen/Qwen3-VL-4B-Instruct | 分块器模型 |

### 7. Stage2 分割后端 — Sa2VA + SAM2

| 参数 | 值 | 说明 |
|---|---|---|
| *(model_path)* | Sa2VA-Qwen3-VL-4B | Stage2 分割主模型 |
| `--sam2-config` | `sam2_hiera_l.yaml` | SAM2 配置 |
| `--sam2-checkpoint` | `sam2_hiera_large.pt` | SAM2 权重 |

---

## 性能概要

| 数据集 | 样本数 | J&F |
|---|---|---|
| MeViS V1 valid_u (793 子集) | 793 | **61.70** |
| MeViS V2 valid_u (完整 869) | 869 | 59.37 |

---

## 来源文件

- `paper_suite.sh` — `main_runs()` 函数，第 288–323 行
- `docs/project_guide/05_Outputs_and_Metrics.md` — 指标记录
- `visualize-app/runs/paper_suite/_reports/paper_final/report.md` — 详细结果表

---

## 变更记录

| 日期 | 说明 |
|---|---|
| 2026-05-03 | 创建标准主线配置文档 |