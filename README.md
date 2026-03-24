# LLM Notebook

从零到一系统学习大语言模型（LLM）— 原理、数学推导与代码实现。

本项目整合了 [Andrej Karpathy](https://github.com/karpathy) 的经典教学代码，并配套了一套完整的中文学习笔记，覆盖深度学习基础到 RLHF 对齐的全栈知识。

---

## 项目结构

```
llm-notebook/
├── notes/                          # 系统学习笔记（Jupyter Notebook）
│   ├── 00_index.ipynb              # 知识体系索引与学习路线
│   ├── 01_deep_learning_foundations.ipynb   # 深度学习基础
│   ├── 02_transformer_attention.ipynb      # Transformer 与注意力机制
│   ├── 03_large_models_scaling.ipynb       # 大模型架构与 Scaling Laws
│   ├── 04_finetuning_peft.ipynb            # 微调与 PEFT
│   ├── 05_rlhf_alignment.ipynb             # RLHF 与对齐
│   ├── 06_inference_optimization.ipynb     # 推理优化与部署
│   ├── interview_notes.ipynb               # 面试知识提炼
│   └── torch_api_practice.ipynb            # PyTorch API 实操手册
│
├── nn-zero-to-hero/                # Karpathy "Neural Networks: Zero to Hero" 课程代码
│   └── lectures/
│       ├── micrograd/              # 手写自动微分引擎
│       └── makemore/               # 字符级语言模型系列（Bigram → MLP → BN → CNN）
│
├── ng-video-lecture/               # Karpathy GPT 视频讲座代码
│   ├── bigram.py                   # Bigram 基线模型
│   └── gpt.py                     # 完整 GPT 实现
│
└── nanoGPT/                        # 完整 GPT-2 训练框架
    ├── model.py                    # GPT 模型定义（支持 Flash Attention / 预训练权重加载）
    ├── train.py                    # 训练脚本（支持 DDP / 混合精度 / 梯度累积）
    ├── sample.py                   # 文本生成
    └── config/                     # 训练配置
```

---

## 学习笔记

笔记采用 **原理 → 数学推导 → 代码实现** 的三层结构，每篇均包含可运行的 PyTorch 代码。

| # | 主题 | 核心内容 |
|---|------|----------|
| 01 | **深度学习基础** | 反向传播手推、激活函数（ReLU/GELU/SwiGLU）、Adam vs AdamW、BN vs LN vs RMSNorm、权重初始化 |
| 02 | **Transformer 与注意力** | Attention 完整推导、Multi-Head 分解、RoPE 位置编码、MQA/GQA/MLA、Flash Attention IO 分析 |
| 03 | **大模型与 Scaling** | GPT → LLaMA 架构演进、Scaling Laws（Chinchilla）、MoE 混合专家、参数量与 FLOPs 计算 |
| 04 | **微调与 PEFT** | LoRA 数学推导与实现、QLoRA（NF4 + 双重量化）、Prompt/Prefix/Adapter 对比、SFT 训练流程 |
| 05 | **RLHF 与对齐** | PPO-Clip 推导、RLHF 三阶段流程、DPO 五步推导、GRPO（DeepSeek）、ORPO/SimPO/KTO |
| 06 | **推理优化** | KV Cache 显存计算、量化原理（INT8/INT4/GPTQ）、Speculative Decoding、PagedAttention/vLLM、模型并行（TP/PP/DP） |

**附录笔记：**

| 文件 | 说明 |
|------|------|
| `interview_notes.ipynb` | 高频面试题整理，从代码项目中提炼关键知识点 |
| `torch_api_practice.ipynb` | PyTorch API 速查手册，覆盖 Tensor 操作、`nn` 模块、混合精度、DDP 等，附完整 Mini GPT 实战 |

---

## 代码项目

### nn-zero-to-hero — 从零构建神经网络

Karpathy [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) 完整课程代码：

| 讲座 | 主题 | 学习目标 |
|------|------|----------|
| micrograd | 自动微分引擎 | 理解反向传播与计算图 |
| makemore Part 1 | Bigram 字符模型 | PyTorch 入门、语言建模基础 |
| makemore Part 2 | MLP 语言模型 | 多层感知机、训练/验证/测试拆分 |
| makemore Part 3 | Batch Normalization | 激活值统计、梯度健康诊断 |
| makemore Part 4 | 手推反向传播 | 不用 autograd 手算梯度 |
| makemore Part 5 | WaveNet 架构 | `torch.nn` 模块化开发 |

### ng-video-lecture — Bigram 到 GPT 的渐进实现

从最简单的 Bigram 模型到完整的多头注意力 Transformer，对应 Karpathy 的 [GPT 讲座视频](https://www.youtube.com/watch?v=kCc8FmEb1nY)：

- `bigram.py` — 单查表模型，体现"无上下文"的语言建模
- `gpt.py` — 完整 GPT（6 层、6 头、384 维），展示注意力机制的威力

### nanoGPT — 生产级 GPT-2 训练框架

[Karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) — 可在 8×A100 上从零复现 GPT-2（124M），核心代码仅约 300 行。

**主要能力：**
- 从 HuggingFace 加载 GPT-2 预训练权重（`from_pretrained()`）
- 分布式训练（DDP / `torchrun`）
- 混合精度（bfloat16 / float16）与 `torch.compile()` 加速
- Flash Attention（PyTorch ≥ 2.0 自动启用）
- 支持 Shakespeare（字符级/BPE）和 OpenWebText 数据集

**快速体验（Shakespeare 字符级 GPT）：**

```bash
cd nanoGPT
pip install torch numpy transformers datasets tiktoken wandb tqdm

# 准备数据
python data/shakespeare_char/prepare.py

# 训练（~3 分钟 on A100，CPU/MPS 也可运行）
python train.py config/train_shakespeare_char.py

# 生成文本
python sample.py --out_dir=out-shakespeare-char
```

---

## 推荐学习路线

```
第 1 周 ── 地基
│  笔记: 01 深度学习基础 + 02 Transformer
│  代码: nn-zero-to-hero (micrograd + makemore)
│  目标: 能手推反向传播，能默写 Scaled Dot-Product Attention
│
第 2 周 ── 核心
│  笔记: 03 大模型架构与 Scaling
│  代码: ng-video-lecture (bigram.py → gpt.py)
│  目标: 理解 GPT → LLaMA 演进，能计算参数量和 FLOPs
│
第 3 周 ── 进阶
│  笔记: 04 微调与 PEFT + 05 RLHF 与对齐
│  代码: nanoGPT（阅读 model.py + train.py）
│  目标: 能推导 LoRA/DPO，理解 RLHF 全流程
│
第 4 周 ── 工程
│  笔记: 06 推理优化 + torch_api_practice.ipynb
│  代码: nanoGPT（实际训练 + 生成）
│  目标: 能分析 KV Cache 显存，选择量化策略
│
查漏补缺: interview_notes.ipynb
```

---

## 环境配置

### 依赖安装

```bash
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

### 硬件建议

| 场景 | 硬件 | 说明 |
|------|------|------|
| 学习笔记 | 任意（CPU 即可） | Notebook 中的代码片段均为轻量示例 |
| Shakespeare 训练 | 单 GPU / Apple MPS | 几分钟到几小时 |
| GPT-2 复现 | 8×A100 40GB | ~4 天训练 |

### 笔记查看

```bash
# Jupyter Notebook
pip install jupyter
jupyter notebook notes/

# 或使用 VS Code 直接打开 .ipynb 文件
```

---

## 致谢

本项目的代码部分来自 [Andrej Karpathy](https://github.com/karpathy) 的开源教学项目：

- [nanoGPT](https://github.com/karpathy/nanoGPT) — GPT-2 训练框架
- [ng-video-lecture](https://github.com/karpathy/ng-video-lecture) — GPT 讲座代码
- [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) — 从零到英雄课程
- [micrograd](https://github.com/karpathy/micrograd) — 自动微分引擎
- [minBPE](https://github.com/karpathy/minbpe) — BPE 分词器

学习笔记部分在上述教学内容的基础上，结合论文原文和社区资料整理而成。

---

## License

本项目中的学习笔记以 [MIT License](LICENSE) 开源。代码子项目各自遵循其原始许可证。
