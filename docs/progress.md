# COAST 进展规范

最后更新：2026-04-28

本文档是 COAST 的长期记忆。它记录了哪些内容已经变得可靠、哪些内容已经验证过，以及接下来应该做什么。

## 当前状态

COAST 已经从一个干净的脚手架演进为可运行的 RefVOS 实验仓库，对应论文主干：

```text
QFrame/LongCLIP -> Sa2VA clip segmentation -> SAM2 full-video propagation -> MeViS J/F/J&F evaluation
```

当前工作分支是 `feature/stage2-sa2va-sam2`。工作区里还有多项未提交的实现变更，包括 Stage2、评估、MeViS key 文件，以及全局批阶段缓存支持。下一步工程工作应该是在扩展实验之前先审查并提交这个稳定基线。

## 已完成

- 环境：
  - GPU 设置使用 uv 来选择 PyTorch CUDA 后端，而不是硬编码某一种架构。
  - vLLM 通过官方 uv/PyTorch 后端路径安装。
  - FlashAttention 的安装被限制为官方预编译 wheel；COAST 不会悄悄从源码编译它。
  - `coast doctor --strict-gpu` 会检查 `nvidia-smi`、CUDA 版 PyTorch、`torchvision`、`vllm`、`flash_attn`、`ftfy`、`pillow`、`setuptools`、`transformers`、`qwen_vl_utils`、`hydra`、`omegaconf`，并继续输出数据集/模型路径状态。

- 数据与 key：
  - MeViS V1 key 集固定为 `keys/mevis_v1.txt`，包含 793 个 key。
  - MeViS V2 key 集固定为 `keys/mevis_v2.txt`，包含 869 个 key。
  - `paper/mevis_v1_main` 使用 V1 的 793-key 论文协议。
  - 旧的 907-key `paper_final` 文件不是默认的论文 key 集。

- 主干执行：
  - Stage1 可以运行真实的 LongCLIP/QFrame 打分。
  - Stage2 可以运行真实的 Sa2VA clip mask 预测和 SAM2 全视频传播。
  - 评估会计算 MeViS 的 `J`、`F` 和 `J&F`，然后写出 `metrics.jsonl`、`state.json` 和 `summary.json`。

- 批缓存：
  - Stage2 缓存默认开启。
  - 缓存现在以真正的批阶段运行：

    ```text
    qframe_scores -> stage1_plans -> clip_masks -> full_masks -> metrics
    ```

  - 它不再是按样本串起来的 `score -> clip -> full -> metrics` 链路。
  - `summary.json` 会记录 `cache_execution=batch_phases`、`cache_phase_order`、缓存命中/未命中计数，以及各阶段的缓存计数。
  - LongCLIP 会在 QFrame 阶段结束后释放。
  - Sa2VA 会在 clip-mask 阶段结束后、SAM2 传播之前释放。

## 已验证证据

- 自动化测试：
  - 最新完整测试套件：`55 passed`。
  - 一个专门的 CLI 测试验证批阶段顺序如下：

    ```text
    score, score, clip, clip, full, full
    ```

- 真实的 MeViS V1 20 样本基线：
  - 非缓存运行：

    ```text
    J   = 0.6189896605933937
    F   = 0.7029785728522996
    J&F = 0.6609841167228466
    ```

  - 批缓存复用运行：

    ```text
    J   = 0.6189896605933937
    F   = 0.7029785728522996
    J&F = 0.6609841167228466
    ```

  - 两次的指标完全一致。

- 真实的批缓存冒烟运行：
  - 冷缓存 2 样本运行已完成，并写入 `cache_execution=batch_phases`。
  - 用新的 run id 复用同一个缓存后，得到 `cache_hits=10`、`cache_misses=0`。
  - 20 样本缓存复用得到 `cache_hits=100`、`cache_misses=0`，且指标与非缓存基线完全一致。

## 后续工作

1. 提交稳定基线。
   - 检查 `git diff`。
   - 不要提交 `runs/`、`.uv-cache/`、模型文件或数据集文件。
   - 把已跟踪的 key 文件以及源码/文档/测试一起提交。
   - 建议的提交信息：

     ```text
     feat: add evaluated Sa2VA SAM2 pipeline with batch cache
     ```

2. 增加面向失败的运行管理。
   - 增加一个简单的仅失败或仅缺失重试模式。
   - 避免把内部流水线步骤暴露给用户。
   - 预期的用户体验仍然是正常的 `coast run` 命令，只带少量重试开关。

3. 提升可观测性。
   - 让 `logs/run.log` 记录每个批阶段的开始和结束。
   - 记录阶段级缓存命中、未命中、失败，以及失败样本 key。
   - 更清晰地分类失败，尤其是 OOM、缺失 GT、模型错误和损坏的产物。

4. 在 V1 稳定后扩展正式实验。
   - 先跑完整 V1 793。
   - 然后再增加 scorer/backend/budget 消融实验。
   - 在主干稳定之前，不要优先处理 LISA、ReferDINO 或 SAM3Lite。

## 运行设置

- 当前论文主干是 `coast_paper61_7 + qframe + sa2va + sam2`。
- MeViS V1 指的是 793-key 文件。
- Stage2 默认启用全局批缓存。
- 用户不应需要记住流水线内部细节。
- GPU 选择仍然通过 `CUDA_VISIBLE_DEVICES` 手动指定。
- 近期目标是稳定跑完完整 V1，而不是增加更多后端。
