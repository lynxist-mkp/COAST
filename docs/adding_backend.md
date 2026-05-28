# 添加后端

后端在 `configs/backend/<name>.yaml` 中声明，并在 `coast.segmentation.Segmenter` 协议之下实现。

后端特定的模型路径请放在 `${model_root}` 模板或本地配置中。不要提交机器上的绝对路径。

当前已经接通的生产后端有：

- `sa2va` — 库内直接调用 (HuggingFace Transformers)
- `lisa` — 外部 runtime，持久 worker 复用模型进程
- `referdino` — 外部 runtime，批量 predictor subprocess

其中 `lisa` 和 `referdino` 通过外部 runtime 封装接入 `coast run --stage stage2`：

- 两者都复用 COAST 当前的 Stage1 选窗、`clip_masks -> full_masks -> metrics` 缓存链路，以及可选的 SAM2 全视频传播。
- 外部后端通过 `src/coast/segmentation/backends/common.py` 中的 `run_predictor_subprocess()` 统一管理子进程调用。
- `coast doctor --backend <name>` 可检查外部仓库路径、Python 解释器、predictor 脚本、config/checkpoint 和运行时状态。

## ReferDINO 环境配置

ReferDINO 外部仓库需要以下适配才能正常工作：

### 外部仓库结构

```
ReferDINO/
├── tools/predict_clip.py    ← COAST 子进程推理入口（需手动创建）
├── configs/                  ← 数据集 YAML 配置
├── ckpt/                     ← 模型检查点（ryt_mevis_swinb.pth）
├── pretrained/               ← GroundingDINO 预训练权重
├── models/GroundingDINO/     ← 模型代码
└── .venv/                    ← Python 虚拟环境 (uv 管理)
```

### RTX 5090 (Blackwell) + CUDA 12.9 环境

```bash
# 1. 升级 PyTorch 到 cu129
uv pip install --python .venv/bin/python \
  "torch>=2.11" "torchvision>=0.26" \
  --index-url https://download.pytorch.org/whl/cu129 --reinstall

# 2. 重编译 MSDA CUDA 扩展
cd models/GroundingDINO/ops
TORCH_CUDA_ARCH_LIST="9.0;12.0" .venv/bin/python setup.py build_ext --inplace

# 3. 安装编译产物到 egg
cp MultiScaleDeformableAttention.cpython-310-x86_64-linux-gnu.so \
   .venv/lib/python3.10/site-packages/MultiScaleDeformableAttention-1.0-py3.10-linux-x86_64.egg/
```

### 验证

```bash
uv run coast doctor --backend referdino
# 预期: stage2: referdino: ok (... runtime=cuda_extension)
```

仍待后续接入的后端优先级是 `mllm-sam2`，然后是 `sam3lite`。
