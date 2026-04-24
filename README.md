# LoRA (Low-Rank Adaptation) 低秩适配实现

可复用的 LoRA 实现，用于在冻结预训练线性层权重的条件下，仅对低秩矩阵进行训练。

## 目录结构

```
08-llm-lora-finetune/
├── requirements.txt      # 依赖文件
├── main.py               # 验证入口脚本
├── README.md            # 本文档
└── src/
    ├── __init__.py      # 模块导出
    ├── lora.py          # LoRA 核心实现
    └── model_wrapper.py # 模型封装与示例模型
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 验证功能

运行验证脚本，验证所有核心功能：

```bash
python main.py
```

验证内容包括：
- LoRA 层基本功能（参数量计算、合并/撤销合并）
- 参数冻结功能
- 前向与反向传播
- 完整模型合并一致性
- LoRA 参数保存与加载

### 2. 基本用法示例

#### 使用 LoRALinear 层

```python
import torch
from src import LoRALinear, count_lora_parameters

# 创建 LoRA 层
lora_layer = LoRALinear(
    in_features=256,
    out_features=128,
    rank=8,           # 低秩 r
    alpha=8,          # 缩放因子
    bias=True,
)

# 参数量对比
param_info = count_lora_parameters(lora_layer)
print(f"原始参数量: {param_info['original_params']}")
print(f"LoRA 参数量: {param_info['lora_params']}")
print(f"减少比例: {param_info['reduction_percent']:.2f}%")

# 前向传播
x = torch.randn(4, 256)
output = lora_layer(x)

# 冻结原始权重，仅训练 LoRA 参数
lora_layer.freeze_pretrained_weights()
```

#### 在现有模型上挂接 LoRA

```python
from src import (
    SmallTransformer,
    apply_lora_to_model,
    freeze_pretrained_weights,
    merge_lora_weights,
)

# 创建示例模型（或加载预训练模型）
model = SmallTransformer(
    vocab_size=1000,
    hidden_dim=64,
    num_layers=2,
    num_heads=2,
)

# 对指定模块应用 LoRA
# target_modules: 名称包含这些字符串的线性层会被替换
apply_lora_to_model(
    model,
    rank=8,
    alpha=8,
    target_modules=["query", "value", "key"],  # 仅对 attention 的 Q/K/V 投影应用 LoRA
)

# 冻结所有非 LoRA 参数
frozen = freeze_pretrained_weights(model)
print(f"冻结的模块数: {len(frozen)}")

# 训练模型（仅 LoRA 参数更新）
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-4,
)

# ... 训练循环 ...
```

#### 合并 LoRA 权重（推理阶段）

```python
# 训练完成后，合并 LoRA 权重到原始线性层
# 合并后，推理时无需额外计算 LoRA 分支
merged = merge_lora_weights(model)
print(f"合并的模块数: {len(merged)}")

# 合并后，模型的前向传播与合并前数值一致
# 可直接用于推理或导出

# 如果需要继续训练，可以撤销合并
from src import unmerge_lora_weights
unmerge_lora_weights(model)
```

#### 保存和加载 LoRA 参数

```python
from src import get_lora_state_dict, load_lora_state_dict

# 保存 LoRA 参数（仅保存 lora_A/lora_B，不保存原始权重）
lora_state = get_lora_state_dict(model)
torch.save(lora_state, "lora_weights.pt")

# 加载 LoRA 参数
# 注意：需要先创建相同结构的模型并应用 LoRA
lora_state = torch.load("lora_weights.pt")
loaded, missing = load_lora_state_dict(model, lora_state, strict=True)
```

## 核心 API 说明

### LoRALinear 类

| 参数 | 说明 |
|------|------|
| `in_features` | 输入特征维度 |
| `out_features` | 输出特征维度 |
| `rank` | LoRA 低秩矩阵的秩 r，越小参数量越少 |
| `alpha` | LoRA 缩放因子，通常设为 rank |
| `dropout` | LoRA 分支的 dropout 概率 |
| `bias` | 原始线性层是否使用 bias |

| 方法 | 说明 |
|------|------|
| `freeze_pretrained_weights()` | 冻结原始权重，仅 LoRA 参数可训练 |
| `unfreeze_all()` | 解冻所有参数 |
| `merge()` | 将 LoRA 权重合并到原始线性层 |
| `unmerge()` | 撤销合并，恢复原始权重 |
| `get_lora_params()` | 获取 LoRA 参数字典 |
| `load_lora_params(params)` | 从字典加载 LoRA 参数 |

### 辅助函数

| 函数 | 说明 |
|------|------|
| `apply_lora_to_model(model, rank, ...)` | 对模型中的指定线性层应用 LoRA |
| `freeze_pretrained_weights(model)` | 冻结模型中所有非 LoRA 参数 |
| `merge_lora_weights(model)` | 合并模型中所有 LoRA 权重 |
| `unmerge_lora_weights(model)` | 撤销所有 LoRA 权重的合并 |
| `get_lora_state_dict(model)` | 提取所有 LoRA 参数的 state_dict |
| `load_lora_state_dict(model, state)` | 加载 LoRA 参数到模型 |
| `count_trainable_parameters(model)` | 统计可训练参数量 |
| `count_lora_parameters(lora_layer)` | 统计 LoRA 层参数量信息 |

## 参数量对比

LoRA 通过低秩矩阵近似，显著减少可训练参数量：

```
原始线性层参数量 = in_features × out_features (+ out_features if bias)

LoRA 参数量 = rank × (in_features + out_features)
```

**示例对比**：

| 配置 | 原始参数量 | LoRA 参数量 (r=8) | 减少比例 |
|------|-----------|-------------------|---------|
| 256 → 128 | 32,896 | 3,072 | 90.66% |
| 512 → 512 | 262,656 | 8,192 | 96.88% |
| 4096 → 4096 | 16,781,312 | 65,536 | 99.61% |

当 `rank << min(in_features, out_features)` 时，参数量减少尤为显著。

## 示例模型

项目中包含两个示例模型用于验证：

### SmallMLP
简单的多层感知机，结构：
```
Linear → GELU → Linear
```

### SmallTransformer
小型 Transformer 模型，包含：
- Token Embedding + Position Embedding
- 多层 Transformer Block（Multi-Head Attention + FFN）
- LayerNorm + LM Head

典型应用场景：对 `query`、`value`、`key` 投影层应用 LoRA。

## 替换真实预训练模型

要将此实现应用到真实预训练模型（如 HuggingFace 模型），只需：

1. 加载预训练模型
2. 使用 `apply_lora_to_model()` 对目标模块应用 LoRA
3. 使用 `freeze_pretrained_weights()` 冻结非 LoRA 参数

```python
from transformers import AutoModelForSequenceClassification
from src import apply_lora_to_model, freeze_pretrained_weights

# 加载预训练模型
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")

# 对 BERT 的 attention 层应用 LoRA
# BERT 的线性层名称通常包含 "query"、"value"、"key"
apply_lora_to_model(
    model,
    rank=8,
    alpha=8,
    target_modules=["query", "value"],  # 仅对 Q、V 投影应用 LoRA
)

# 冻结非 LoRA 参数
freeze_pretrained_weights(model)

# 正常训练...
```

## 注意事项

1. **秩 r 的选择**：r 越小参数量越少，但可能影响下游任务性能。常用值：4、8、16、32。

2. **目标模块选择**：通常对 attention 的 Q、V 投影应用 LoRA 即可获得良好效果。

3. **合并后推理**：训练完成后建议合并 LoRA 权重，推理性能与原始模型一致。

4. **参数保存**：使用 `get_lora_state_dict()` 仅保存 LoRA 参数，文件体积极小。
