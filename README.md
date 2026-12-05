# ELEC4542 Project — ChartQA with Qwen3.5-2B (LoRA Fine-Tuning)

本仓库用于 ELEC4542 个人课程项目（第 3 题）：基于 **ChartQA** 数据集对 **`Qwen/Qwen3.5-2B`** 进行图表问答（Visual QA）推理与 LoRA 微调，对比预训练基线与微调模型的表现。

> 说明：项目文档与操作说明使用中文；提示词、问答数据、示例分析及报告内容统一使用英文。

---

## 1. 当前运行环境与部署说明

### 1.1 已实测环境（当前 Mac）
- **系统**：macOS 14.6.1 (`arm64`)，Apple M3，16 GB 统一内存
- **Python**：`3.12.3`（项目虚拟环境 `.venv/bin/python`）
- **核心依赖**：`torch==2.14.1`、`torchvision==0.29.1`、`transformers==5.26.0`、`accelerate==1.16.0`、`huggingface_hub==2.4.0`、`datasets==5.2.0`、`Pillow==13.0.0`
- **兼容性记录**：`torch 2.15.0` 在 macOS 14 的 MPS 后端会触发 `NSInvalidArgumentException: -[MPSNDArray arrayViewWithShape:strides:]`（该 API 仅存在于 macOS 15+）。将 PyTorch 锁定为 `2.14.1` 后，MPS `bfloat16` 推理运行正常。

### 1.2 迁移到 Windows（原生或 WSL2）的部署步骤
请勿直接复用从 Mac 复制过来的 `.venv`，在 Windows 或 WSL2 上重新创建虚拟环境：

**Windows 原生（PowerShell）**：
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# 如有 NVIDIA GPU，请先按 https://pytorch.org/get-started/locally/ 安装对应 CUDA 版本的 torch/torchvision
pip install -r requirements.txt
```

**WSL2（Ubuntu / Linux，推荐用于后续 LoRA 训练）**：
```bash
python3 -m venv .venv_wsl
source .venv_wsl/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. 可重复执行的命令

以下命令默认在项目根目录执行（macOS / Linux 用 `.venv/bin/python`，Windows 用 `.\.venv\Scripts\python.exe`）：

### 2.1 验证数据与评分程序
```bash
# 重新生成 10 道练习题预览（outputs: data/chartqa/samples/preview.html）
.venv/bin/python prepare_samples.py

# 运行评分与推理工具单元测试（9 项）
.venv/bin/python -m unittest -v test_score_chartqa test_run_inference

# 复现手写演示答案评分（预期 7/10 = 70%）
.venv/bin/python score_chartqa.py \
  --references data/chartqa/samples/train_first10.jsonl \
  --predictions data/chartqa/samples/demo_predictions.jsonl
```

### 2.2 真实模型推理（`Qwen/Qwen3.5-2B`）
模型 revision 锁定为 `15852e8c16360a2fea060d615a32b45270f8a8fc`。默认关闭 thinking（`enable_thinking=False`），贪婪解码（`do_sample=False`），`max_new_tokens=32`，英文提示词：
> `Answer the question based on the chart. Return only the short answer.`

```bash
# 单题冒烟测试（--show-prompt 会打印渲染后的输入模板）
.venv/bin/python run_inference.py \
  --output-dir outputs/smoke_test_1q \
  --limit 1 \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc \
  --show-prompt

# 运行全部 10 道练习题（支持断点续跑：重复执行同一命令会自动跳过 status=ok 的样本）
.venv/bin/python run_inference.py \
  --output-dir outputs/baseline_train10_qwen35_2b_nothink \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc
```
*(在 NVIDIA GPU 机器上 `--device auto` 会自动选择 `cuda`；在 Mac 上会自动选择 `mps`。)*

### 2.3 自动评分
```bash
.venv/bin/python score_chartqa.py \
  --references data/chartqa/samples/train_first10.jsonl \
  --predictions outputs/baseline_train10_qwen35_2b_nothink/predictions.jsonl \
  --output outputs/baseline_train10_qwen35_2b_nothink/score.json
```

---

## 3. 输出文件说明

每次推理会在 `--output-dir` 下生成以下可追溯文件：

| 文件 | 说明 |
|---|---|
| `run_config.json` | 模型 ID、revision、adapter、设备与精度、提示词、thinking 设置、图像预处理参数、生成参数、随机种子、依赖版本与硬件信息 |
| `predictions.jsonl` | 每题最新一条预测（含 `id`、`prediction`、`raw_output`、`latency_seconds`、`status`、`error`、`num_image_tokens` 等），直接供 `score_chartqa.py` 读取 |
| `attempts.jsonl` | 追加式运行日志，保留所有尝试和失败记录 |
| `run_summary.json` | 样本计数、成功/失败数、加载与推理耗时、峰值加速卡显存 |
| `score.json` | `score_chartqa.py` 输出的总体准确率与逐题判定结果 |

---

## 4. 第一轮 10 题实测摘要（练习集验证）

- **输出目录**：`outputs/baseline_train10_qwen35_2b_nothink/`
- **预期 / 成功 / 失败或缺失**：10 / 10 / 0
- **准确率**：**5 / 10（50.0%）**（仅用于流程验证，样本来自训练集，不作为正式测试成绩）
- **耗时**：模型加载 `15.40 s`；10 题推理总耗时 `27.68 s`（不含加载），平均 `2.76 s/题`
- **峰值显存**：`4.66 GB`（MPS `driver_allocated_memory`）
- **初步错题观察**：5 道错题均集中在需要多步计数或算术运算的题目（计数 `5 vs 6`、交点数 `2 vs 1`、求和 `103 vs 95` 和 `109 vs 99`、做差 `10 vs 49`），而直接查值/找年份/比较大小类题目全部答对（5/5），符合关闭 thinking 时 2B 模型的典型表现。

---

## 5. 下一阶段：正式基线与 LoRA 微调入口

基于本次实测（`bfloat16` 推理占用 ~4.7 GB，单题约 2.8 s；注意 Mac 上无 `causal_conv1d` / `flash-linear-attention` CUDA 内核，训练强烈建议在 NVIDIA GPU 环境进行）：

1. **补齐图像数据**：按 `data/chartqa/download_manifest.json` 对应 commit（`044eabfc306abfe9340c5741f0093aefc5973d06`）下载完整的 `train`、`val`、`test` 图表 PNG，并固化样本清单与随机种子。
2. **正式基线评测**：在固定测试集（`test_human` + `test_augmented`，共 2,500 题，或按时间预算固定子集并记录抽样种子）上运行 `run_inference.py` + `score_chartqa.py`，保存预训练基线。
3. **LoRA 微调（建议 NVIDIA GPU >= 16 GB VRAM，如 T4 / L4 / A10 / RTX 4060 Ti 16G+）**：
   - 安装训练依赖：`peft`、`trl`（或自写 PyTorch/HF `Trainer` 循环），可选 `bitsandbytes`（仅在显存不足时使用 QLoRA，并保持微调前后评估精度可比）。
   - 以视觉+语言投影层 LoRA（如 `q_proj, k_proj, v_proj, o_proj` 及可选视觉投影层）为起点，保持与推理一致的 `AutoProcessor` 图像处理和 `enable_thinking=False` 模板。
   - 严格实现 **answer-only loss masking**：将 prompt 与图像 token 位置的 labels 设为 `-100`，仅在参考答案 token（及结束符）上计算交叉熵损失。
   - 用 `val` 集选择学习率、epoch 和最佳 checkpoint；训练完成后，使用 `run_inference.py --adapter <checkpoint_dir>` 在完全相同的测试题、提示词和生成参数下重新评测，对比改善与退步案例。
