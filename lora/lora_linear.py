import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA (Low-Rank Adaptation) 线性层包装器。
    
    通过在预训练线性层旁添加低秩矩阵 A 和 B 来实现参数高效微调。
    前向传播: output = original_output + (x @ B @ A) * alpha / r
    
    参数量比较:
    - 原始线性层: in_features * out_features
    - LoRA 新增: r * (in_features + out_features)
    - 当 r << min(in_features, out_features) 时，参数量显著减少
    
    Args:
        linear_layer: 预训练的 nn.Linear 层
        r: LoRA 秩，越小参数量越少，通常取 4, 8, 16, 32, 64
        alpha: LoRA 缩放因子，通常设为 r 或 2*r，用于稳定训练
        lora_dropout: LoRA 分支的 dropout 概率，0 表示不使用 dropout
        merge_weights: 是否在初始化时合并 LoRA 权重到原权重（推理时用）
    """
    
    def __init__(
        self,
        linear_layer: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        lora_dropout: float = 0.0,
        merge_weights: bool = False,
    ):
        super().__init__()
        
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.merge_weights = merge_weights
        
        self.linear = linear_layer
        self.in_features = linear_layer.in_features
        self.out_features = linear_layer.out_features
        
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r))
        
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()
        
        self._freeze = True
        self._merged = False
        
        self.reset_parameters()
        
        if merge_weights:
            self.merge()
    
    def reset_parameters(self):
        """初始化 LoRA 参数: A 用正态分布，B 初始化为零"""
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B)
    
    @property
    def merged(self) -> bool:
        """返回 LoRA 权重是否已合并到原线性层"""
        return self._merged
    
    def merge(self):
        """
        将 LoRA 权重合并到原线性层权重中。
        
        合并公式: W_merged = W + B @ A * scaling
        
        合并后，推理时只需执行一次线性层前向传播，
        无需再计算 LoRA 分支，提高推理效率。
        """
        if self._merged:
            return
        
        with torch.no_grad():
            lora_weights = self.lora_B @ self.lora_A * self.scaling
            self.linear.weight.data += lora_weights
            
            if self.linear.bias is not None:
                pass
        
        self._merged = True
        self._freeze = True
    
    def unmerge(self):
        """
        撤销 LoRA 权重合并，恢复原始线性层权重。
        
        注意: 此操作只有在 merge() 之后且未对合并后的权重
        进行其他修改时才正确。
        """
        if not self._merged:
            return
        
        with torch.no_grad():
            lora_weights = self.lora_B @ self.lora_A * self.scaling
            self.linear.weight.data -= lora_weights
        
        self._merged = False
    
    def train(self, mode: bool = True):
        """设置训练/评估模式"""
        super().train(mode)
        
        if mode and self._merged:
            self.unmerge()
        
        return self
    
    def eval(self):
        """设置评估模式"""
        return self.train(False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        如果已合并权重，直接使用原线性层前向传播。
        否则，计算原输出加上 LoRA 分支输出。
        
        Args:
            x: 输入张量，形状为 (..., in_features)
            
        Returns:
            输出张量，形状为 (..., out_features)
        """
        if self._merged:
            return self.linear(x)
        
        original_output = self.linear(x)
        
        x_dropout = self.lora_dropout(x)
        lora_output = (x_dropout @ self.lora_A.transpose(0, 1)) @ self.lora_B.transpose(0, 1)
        lora_output = lora_output * self.scaling
        
        return original_output + lora_output
    
    def get_lora_params(self) -> dict:
        """
        获取 LoRA 相关参数（用于保存/加载）。
        
        Returns:
            包含 lora_A, lora_B, r, alpha 的字典
        """
        return {
            "lora_A": self.lora_A.data.clone(),
            "lora_B": self.lora_B.data.clone(),
            "r": self.r,
            "alpha": self.alpha,
            "scaling": self.scaling,
        }
    
    def load_lora_params(self, params: dict):
        """
        加载 LoRA 参数。
        
        Args:
            params: 包含 lora_A, lora_B 的字典
        """
        if self._merged:
            self.unmerge()
        
        with torch.no_grad():
            self.lora_A.data.copy_(params["lora_A"])
            self.lora_B.data.copy_(params["lora_B"])
            
            if "r" in params:
                self.r = params["r"]
            if "alpha" in params:
                self.alpha = params["alpha"]
                self.scaling = self.alpha / self.r
    
    def count_parameters(self) -> dict:
        """
        统计参数量。
        
        Returns:
            包含 total, original, lora 的参数量字典
        """
        original_params = self.linear.weight.numel()
        if self.linear.bias is not None:
            original_params += self.linear.bias.numel()
        
        lora_params = self.lora_A.numel() + self.lora_B.numel()
        
        return {
            "total": original_params + lora_params,
            "original": original_params,
            "lora": lora_params,
            "lora_ratio": lora_params / original_params if original_params > 0 else 0.0,
        }
