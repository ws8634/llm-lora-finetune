# LoRA (Low-Rank Adaptation) 低秩适配实现

可复用的 LoRA 实现，用于在冻结预训练线性层权重的条件下，仅对低秩矩阵进行训练。

## 目录结构

```
08-llm-lora-finetune/
├── lora/                          # LoRA 核心模块
│   ├── __init__.py               # 模块导出
│   ├── lora_linear.py            # LoRA 线性层包装器
│   └── lora_manager.py           # LoRA 管理器（批量应用/管理）
├── validate_lora.py              # 验证入口脚本
├── requirements.txt              # Python 依赖
└── README.md                     # 本说明文件
```

## 核心概念

### 参数量对比

对于一个形状为 `(out_features, in_features)` 的线性层：

- **原始参数量**: `in_features * out_features + out_features` (含 bias)
- **LoRA 新增参数量**: `r * (in_features + out_features)`

**示例**: 线性层 (4096, 4096), r=8
- 原始: ~16M 参数
- LoRA: ~64K 参数
- 比例: **约 0.4%**

### 前向传播公式

```
output = W @ x + (B @ A @ x) * (alpha / r)
```

其中:
- `W`: 原始线性层权重（冻结）
- `A`: 低秩矩阵 A，形状 (r, in_features)，用 kaiming 初始化
- `B`: 低秩矩阵 B，形状 (out_features, r)，初始化为 0
- `alpha`: 缩放因子，通常设为 r 或 2*r
- `scaling = alpha / r`: 实际缩放比例

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 方式 1: 直接使用 LoRALinear 包装单个线性层

```python
import torch
import torch.nn as nn
from lora import LoRALinear

# 创建一个线性层
linear = nn.Linear(512, 256)

# 用 LoRA 包装，秩 r=8
lora_linear = LoRALinear(linear, r=8, alpha=16)

# 查看参数量
stats = lora_linear.count_parameters()
print(f"原始参数: {stats['original']:,}")
print(f"LoRA 参数: {stats['lora']:,}")
print(f"比例: {stats['lora_ratio']:.2%}")

# 前向传播
x = torch.randn(2, 10, 512)
output = lora_linear(x)
```

### 方式 2: 使用 LoRAManager 批量管理（推荐）

```python
import torch.nn as nn
from lora import LoRAManager

# 假设你有一个模型
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(512, 512)
        self.k_proj = nn.Linear(512, 512)
        self.v_proj = nn.Linear(512, 512)
        self.out_proj = nn.Linear(512, 512)
        self.ffn = nn.Linear(512, 2048)

model = MyModel()

# 创建 LoRA 管理器
lora_manager = LoRAManager(
    model,
    r=8,
    alpha=16,
    target_modules=["q_proj", "v_proj"],  # 只应用于这些层（部分匹配）
    lora_dropout=0.1,
)

# 应用 LoRA
lora_manager.apply_lora()

# 冻结原权重，仅 LoRA 参数可训练
trainable_params = lora_manager.mark_only_lora_as_trainable(bias="none")
print(f"可训练参数: {trainable_params}")

# 查看统计
stats = lora_manager.count_parameters()
print(f"LoRA 层数量: {stats['num_lora_layers']}")
print(f"LoRA 参数量: {stats['total_lora_params']:,}")
print(f"LoRA/原始 比例: {stats['lora_ratio']:.2%}")
```

### 训练流程

```python
import torch
import torch.nn.functional as F
from torch.optim import AdamW

# 准备数据
x = torch.randn(4, 10, 512)
target = torch.randn(4, 10, 512)

# 设置优化器（只优化可训练参数）
optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

# 训练循环
model.train()
for step in range(100):
    optimizer.zero_grad()
    output = model(x)
    loss = F.mse_loss(output, target)
    loss.backward()
    optimizer.step()
    
    if step % 10 == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")
```

### 推理：合并 LoRA 权重

训练完成后，可以将 LoRA 权重合并到原线性层中，提高推理效率：

```python
# 切换到评估模式
model.eval()

# 合并 LoRA 权重
lora_manager.merge()

# 现在可以像普通模型一样推理，无需额外计算
with torch.no_grad():
    output = model(x)

# 如果需要继续训练，可以撤销合并
lora_manager.unmerge()
model.train()
```

### 保存和加载 LoRA 参数

```python
# 保存 LoRA 参数（仅保存低秩矩阵，非常小）
lora_params = lora_manager.get_lora_params()
torch.save(lora_params, "lora_weights.pt")

# 加载 LoRA 参数
loaded_params = torch.load("lora_weights.pt")
lora_manager.load_lora_params(loaded_params)
```

## API 参考

### LoRALinear

**参数**:
- `linear_layer`: nn.Linear - 要包装的原始线性层
- `r`: int - LoRA 秩，默认 8。越小参数量越少，但表达能力也降低
- `alpha`: int - 缩放因子，默认 16。通常设为 r 或 2*r
- `lora_dropout`: float - LoRA 分支的 dropout 概率，默认 0.0
- `merge_weights`: bool - 是否在初始化时合并权重，默认 False

**方法**:
- `forward(x)`: 前向传播
- `merge()`: 合并 LoRA 权重到原线性层
- `unmerge()`: 撤销合并
- `get_lora_params()`: 获取 LoRA 参数字典
- `load_lora_params(params)`: 加载 LoRA 参数
- `count_parameters()`: 统计参数量

**属性**:
- `merged`: bool - 是否已合并权重

### LoRAManager

**参数**:
- `model`: nn.Module - 要应用 LoRA 的模型
- `r`: int - LoRA 秩
- `alpha`: int - 缩放因子
- `lora_dropout`: float - dropout 概率
- `target_modules`: List[str] | None - 目标模块名列表（支持部分匹配）。
  - `None`: 应用于所有 nn.Linear 层
  - `["q_proj", "v_proj"]`: 应用于名称包含这些字符串的层
- `exclude_modules`: List[str] | None - 排除的模块名列表
- `merge_weights`: bool - 是否初始合并

**方法**:
- `apply_lora()`: 应用 LoRA 到目标层
- `remove_lora()`: 移除所有 LoRA，恢复原始层
- `mark_only_lora_as_trainable(bias="none")`: 冻结原权重，仅 LoRA 可训练
  - `bias="none"`: 所有 bias 都冻结
  - `bias="all"`: 所有 bias 都可训练
  - `bias="lora_only"`: 仅 LoRA 相关的 bias 可训练
- `get_trainable_parameters()`: 获取可训练参数名列表
- `count_trainable_parameters()`: 统计可训练参数数量
- `merge()`: 合并所有 LoRA 权重
- `unmerge()`: 撤销所有合并
- `get_lora_params()`: 获取所有 LoRA 参数
- `load_lora_params(params)`: 加载 LoRA 参数
- `count_parameters()`: 统计参数量

## 验证脚本

运行验证脚本确认实现正确：

```bash
python validate_lora.py
```

验证内容包括：
1. LoRA 参数量统计验证
2. 初始化时（B=0）输出一致性验证
3. 合并前后输出数值一致性验证（误差 < 1e-5）
4. 可训练参数标记验证
5. 前向/反向传播验证
6. 完整模型批量应用验证

## 在真实预训练模型中使用

以 HuggingFace Transformers 为例：

```python
from transformers import AutoModelForCausalLM
from lora import LoRAManager

# 加载预训练模型
model = AutoModelForCausalLM.from_pretrained("gpt2")

# 应用 LoRA（通常只对 attention 的 q_proj 和 v_proj 应用）
lora_manager = LoRAManager(
    model,
    r=8,
    alpha=16,
    target_modules=["q_proj", "v_proj"],  # 根据模型结构调整
)
lora_manager.apply_lora()

# 冻结原权重
lora_manager.mark_only_lora_as_trainable()

# ... 正常训练 ...

# 推理前合并
lora_manager.merge()

# 保存完整模型（包含合并后的权重）
# model.save_pretrained("merged_model")

# 或者只保存 LoRA 参数（推荐，文件极小）
# torch.save(lora_manager.get_lora_params(), "lora_adapter.pt")
```

**注意**: 不同模型的线性层命名可能不同，常见命名包括：
- `q_proj`, `k_proj`, `v_proj`, `out_proj` (Llama, Mistral)
- `query`, `key`, `value` (BERT, GPT-2)
- `c_attn` (GPT-2 的合并 attention)

可以使用 `print([name for name, _ in model.named_modules()])` 查看模型结构。

## 参考文献

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [PEFT: Parameter-Efficient Fine-Tuning](https://github.com/huggingface/peft)
