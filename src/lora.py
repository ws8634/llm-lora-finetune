import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class LoRALinear(nn.Module):
    """
    LoRA (Low-Rank Adaptation) 低秩适配线性层封装。
    
    在冻结预训练线性层权重的条件下，仅对低秩矩阵进行训练。
    前向传播公式: y = Wx + BAx，其中：
    - W: 原始预训练权重 (out_features x in_features)
    - A: 低秩矩阵 A (rank x in_features)，用小的随机值初始化
    - B: 低秩矩阵 B (out_features x rank)，初始化为 0
    
    参数量对比:
    - 原始线性层参数量: in_features * out_features
    - LoRA 参数量: rank * (in_features + out_features)
    当 rank << min(in_features, out_features) 时，参数量显著减少。
    
    Args:
        in_features: 输入特征维度
        out_features: 输出特征维度
        rank: LoRA 低秩矩阵的秩 r，越小参数量越少
        alpha: LoRA 缩放因子，通常设为 rank 或类似值
        dropout: LoRA 分支的 dropout 概率，0 表示不使用 dropout
        bias: 原始线性层是否使用 bias
        lora_dropout: LoRA 分支的 dropout 概率（与 dropout 参数一致，为了兼容）
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: int = 8,
        dropout: float = 0.0,
        bias: bool = True,
        lora_dropout: Optional[float] = None,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        if lora_dropout is None:
            lora_dropout = dropout
        
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
        if rank > 0:
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            
            if lora_dropout > 0.0:
                self.lora_dropout = nn.Dropout(p=lora_dropout)
            else:
                self.lora_dropout = nn.Identity()
            
            self._init_lora_weights()
        
        self._merged = False
        self._original_weight = None
        self._original_bias = None
    
    def _init_lora_weights(self):
        """
        初始化 LoRA 权重：
        - lora_A: 使用小的随机值（类似于 kaiming 均匀初始化）
        - lora_B: 初始化为 0，确保初始时 LoRA 分支对输出无影响
        """
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)
    
    def freeze_pretrained_weights(self):
        """
        冻结预训练权重（原始线性层的 weight 和 bias），
        仅保留 LoRA 参数可训练。
        """
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False
        
        if hasattr(self, "lora_A"):
            self.lora_A.requires_grad = True
            self.lora_B.requires_grad = True
    
    def unfreeze_all(self):
        """
        解冻所有参数，包括原始权重和 LoRA 参数。
        """
        self.linear.weight.requires_grad = True
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = True
        
        if hasattr(self, "lora_A"):
            self.lora_A.requires_grad = True
            self.lora_B.requires_grad = True
    
    def merge(self):
        """
        将 LoRA 权重合并到原始线性层权重中。
        合并后，前向传播仅使用单个线性层，无需额外计算 LoRA 分支。
        
        合并公式: W_merged = W + (B @ A) * scaling
        """
        if self._merged or self.rank <= 0:
            return
        
        self._original_weight = self.linear.weight.data.clone()
        if self.linear.bias is not None:
            self._original_bias = self.linear.bias.data.clone()
        
        lora_weight = (self.lora_B @ self.lora_A) * self.scaling
        self.linear.weight.data += lora_weight
        
        self._merged = True
    
    def unmerge(self):
        """
        撤销合并操作，恢复原始权重。
        """
        if not self._merged or self._original_weight is None:
            return
        
        self.linear.weight.data = self._original_weight
        if self._original_bias is not None and self.linear.bias is not None:
            self.linear.bias.data = self._original_bias
        
        self._original_weight = None
        self._original_bias = None
        self._merged = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        如果已合并（merged=True），直接使用原始线性层。
        否则，原始输出 + LoRA 分支输出。
        """
        if self._merged or self.rank <= 0:
            return self.linear(x)
        
        base_out = self.linear(x)
        
        lora_out = F.linear(
            self.lora_dropout(x),
            self.lora_A,
            bias=None
        )
        lora_out = F.linear(
            lora_out,
            self.lora_B,
            bias=None
        )
        lora_out = lora_out * self.scaling
        
        return base_out + lora_out
    
    def get_lora_params(self) -> dict:
        """
        获取 LoRA 参数字典，用于保存和加载。
        """
        if self.rank <= 0:
            return {}
        
        return {
            "lora_A": self.lora_A.data.clone(),
            "lora_B": self.lora_B.data.clone(),
            "rank": self.rank,
            "alpha": self.alpha,
        }
    
    def load_lora_params(self, params: dict):
        """
        从字典加载 LoRA 参数。
        """
        if self.rank <= 0 or "lora_A" not in params:
            return
        
        if params["rank"] != self.rank:
            raise ValueError(f"Rank mismatch: expected {self.rank}, got {params['rank']}")
        
        self.lora_A.data = params["lora_A"].to(self.lora_A.device)
        self.lora_B.data = params["lora_B"].to(self.lora_B.device)
    
    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, merged={self._merged}"
        )


def count_trainable_parameters(model: nn.Module) -> Tuple[int, dict]:
    """
    统计模型中可训练的参数量和参数名。
    
    Returns:
        (总参数量, {参数名: 参数量})
    """
    trainable_params = {}
    total_params = 0
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            param_count = param.numel()
            trainable_params[name] = param_count
            total_params += param_count
    
    return total_params, trainable_params


def count_lora_parameters(lora_layer: LoRALinear) -> dict:
    """
    统计 LoRA 层的参数量信息，包括与原始线性层的对比。
    
    Returns:
        {
            "original_params": 原始线性层参数量,
            "lora_params": LoRA 参数量,
            "reduction_ratio": 参数量减少比例,
            "in_features": 输入维度,
            "out_features": 输出维度,
            "rank": LoRA 秩 r,
        }
    """
    original_params = lora_layer.in_features * lora_layer.out_features
    if lora_layer.linear.bias is not None:
        original_params += lora_layer.out_features
    
    if lora_layer.rank <= 0:
        lora_params = 0
    else:
        lora_params = lora_layer.rank * (lora_layer.in_features + lora_layer.out_features)
    
    reduction_ratio = 1.0 - (lora_params / original_params) if original_params > 0 else 0.0
    
    return {
        "original_params": original_params,
        "lora_params": lora_params,
        "reduction_ratio": reduction_ratio,
        "reduction_percent": reduction_ratio * 100,
        "in_features": lora_layer.in_features,
        "out_features": lora_layer.out_features,
        "rank": lora_layer.rank,
    }


def create_lora_from_linear(
    linear_layer: nn.Linear,
    rank: int = 8,
    alpha: int = 8,
    dropout: float = 0.0,
) -> LoRALinear:
    """
    从已有的 nn.Linear 创建 LoRALinear 层，保留原始权重。
    
    这是将预训练模型中的线性层替换为 LoRA 层的便捷方法。
    
    Args:
        linear_layer: 原始 nn.Linear 层
        rank: LoRA 秩 r
        alpha: LoRA 缩放因子
        dropout: LoRA dropout 概率
    
    Returns:
        初始化好的 LoRALinear 层，包含原始权重
    """
    in_features = linear_layer.in_features
    out_features = linear_layer.out_features
    has_bias = linear_layer.bias is not None
    
    lora_layer = LoRALinear(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        bias=has_bias,
    )
    
    lora_layer.linear.weight.data = linear_layer.weight.data.clone()
    if has_bias:
        lora_layer.linear.bias.data = linear_layer.bias.data.clone()
    
    return lora_layer
