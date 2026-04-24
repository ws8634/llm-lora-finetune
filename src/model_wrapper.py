import torch
import torch.nn as nn
from typing import List, Optional, Dict, Any, Union, Callable, Tuple
from .lora import LoRALinear, create_lora_from_linear, count_trainable_parameters


def apply_lora_to_model(
    model: nn.Module,
    rank: int = 8,
    alpha: int = 8,
    dropout: float = 0.0,
    target_modules: Optional[List[str]] = None,
    exclude_modules: Optional[List[str]] = None,
    module_filter_fn: Optional[Callable[[str, nn.Module], bool]] = None,
) -> nn.Module:
    """
    将 LoRA 应用到模型中的指定线性层。
    
    遍历模型的所有子模块，将符合条件的 nn.Linear 替换为 LoRALinear。
    
    Args:
        model: 目标模型
        rank: LoRA 秩 r
        alpha: LoRA 缩放因子
        dropout: LoRA dropout 概率
        target_modules: 目标模块名称列表（部分匹配即可）。
            例如 ["query", "value"] 会匹配所有名称包含 "query" 或 "value" 的线性层。
            如果为 None，则尝试匹配所有 nn.Linear 层。
        exclude_modules: 要排除的模块名称列表（部分匹配）
        module_filter_fn: 自定义过滤函数，接收 (name, module)，返回 True 表示应用 LoRA
    
    Returns:
        应用了 LoRA 的模型（原地修改后返回）
    
    Example:
        >>> # 对 Transformer 中的 Q、V 投影应用 LoRA
        >>> model = SmallTransformer()
        >>> apply_lora_to_model(
        ...     model, 
        ...     rank=8, 
        ...     target_modules=["query", "value"]
        ... )
    """
    
    def should_apply_lora(name: str, module: nn.Module) -> bool:
        if not isinstance(module, nn.Linear):
            return False
        
        if isinstance(module, LoRALinear):
            return False
        
        if module_filter_fn is not None:
            return module_filter_fn(name, module)
        
        if exclude_modules is not None:
            for exclude_pattern in exclude_modules:
                if exclude_pattern in name:
                    return False
        
        if target_modules is None:
            return True
        
        for target_pattern in target_modules:
            if target_pattern in name:
                return True
        
        return False
    
    def _replace_module(model: nn.Module, parent_name: str = ""):
        for name, child in model.named_children():
            full_name = f"{parent_name}.{name}" if parent_name else name
            
            if should_apply_lora(full_name, child):
                lora_layer = create_lora_from_linear(
                    child, rank=rank, alpha=alpha, dropout=dropout
                )
                setattr(model, name, lora_layer)
            else:
                _replace_module(child, full_name)
    
    _replace_module(model)
    return model


def freeze_pretrained_weights(model: nn.Module) -> List[str]:
    """
    冻结模型中所有非 LoRA 参数，仅保留 LoRA 参数可训练。
    
    遍历所有子模块：
    - 对于 LoRALinear：调用 freeze_pretrained_weights()
    - 对于其他模块：冻结所有参数
    
    Args:
        model: 目标模型
    
    Returns:
        被冻结的模块名称列表
    """
    frozen_modules = []
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            module.freeze_pretrained_weights()
            frozen_modules.append(f"{name} (LoRALinear)")
        elif isinstance(module, nn.Linear):
            for param in module.parameters():
                param.requires_grad = False
            frozen_modules.append(f"{name} (Linear)")
        elif list(module.children()):
            pass
        else:
            for param in module.parameters():
                param.requires_grad = False
    
    return frozen_modules


def unfreeze_all_weights(model: nn.Module):
    """
    解冻模型中所有参数。
    """
    for param in model.parameters():
        param.requires_grad = True


def merge_lora_weights(model: nn.Module) -> List[str]:
    """
    合并模型中所有 LoRALinear 的 LoRA 权重到原始线性层。
    
    合并后，推理时可以使用单个线性层，无需额外计算 LoRA 分支。
    
    Args:
        model: 目标模型
    
    Returns:
        被合并的模块名称列表
    """
    merged_modules = []
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            module.merge()
            merged_modules.append(name)
    
    return merged_modules


def unmerge_lora_weights(model: nn.Module) -> List[str]:
    """
    撤销模型中所有 LoRALinear 的合并操作，恢复原始权重。
    
    Args:
        model: 目标模型
    
    Returns:
        被撤销合并的模块名称列表
    """
    unmerged_modules = []
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
            unmerged_modules.append(name)
    
    return unmerged_modules


def get_lora_state_dict(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    """
    从模型中提取所有 LoRA 参数的 state_dict，用于保存。
    
    只保存 LoRA 相关参数（lora_A, lora_B 等），不保存原始权重。
    
    Args:
        model: 目标模型
    
    Returns:
        {模块路径: LoRA 参数字典}
    """
    lora_state = {}
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            params = module.get_lora_params()
            if params:
                lora_state[name] = params
    
    return lora_state


def load_lora_state_dict(
    model: nn.Module,
    lora_state: Dict[str, Dict[str, Any]],
    strict: bool = True
) -> Tuple[List[str], List[str]]:
    """
    加载 LoRA 参数到模型中。
    
    Args:
        model: 目标模型
        lora_state: 从 get_lora_state_dict 保存的状态
        strict: 是否严格匹配模块名称
    
    Returns:
        (成功加载的模块列表, 缺失/不匹配的模块列表)
    """
    loaded_modules = []
    missing_modules = []
    
    for name, lora_params in lora_state.items():
        module = _get_module_by_path(model, name)
        
        if module is None:
            if strict:
                raise ValueError(f"Module '{name}' not found in model")
            missing_modules.append(name)
            continue
        
        if not isinstance(module, LoRALinear):
            if strict:
                raise ValueError(f"Module '{name}' is not a LoRALinear")
            missing_modules.append(name)
            continue
        
        try:
            module.load_lora_params(lora_params)
            loaded_modules.append(name)
        except Exception as e:
            if strict:
                raise
            missing_modules.append(f"{name}: {str(e)}")
    
    return loaded_modules, missing_modules


def _get_module_by_path(model: nn.Module, path: str) -> Optional[nn.Module]:
    """
    通过点分隔的路径获取模型中的子模块。
    
    例如: "encoder.layers.0.attention.query"
    """
    if not path:
        return model
    
    parts = path.split(".")
    current = model
    
    for part in parts:
        if hasattr(current, part):
            current = getattr(current, part)
        elif part.isdigit() and hasattr(current, "__getitem__"):
            current = current[int(part)]
        else:
            return None
    
    return current


class SmallMLP(nn.Module):
    """
    小型 MLP 模型，用于验证 LoRA 功能。
    
    结构:
        Linear(hidden_dim, hidden_dim) -> GELU -> Linear(hidden_dim, output_dim)
    
    可替换其中的线性层为 LoRA 层进行验证。
    """
    
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 128,
        output_dim: int = 32,
        num_layers: int = 2,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers):
            next_dim = hidden_dim if i < num_layers - 1 else output_dim
            layers.append(nn.Linear(current_dim, next_dim))
            if i < num_layers - 1:
                layers.append(nn.GELU())
            current_dim = next_dim
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SmallTransformerBlock(nn.Module):
    """
    小型 Transformer Block，用于验证 LoRA 功能。
    
    包含:
        - Multi-Head Attention (简化版，单头)
        - Feed-Forward Network
        
    典型的 LoRA 应用场景是替换 attention 中的 Q、K、V 投影。
    """
    
    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim),
        )
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        residual = x
        x = self.norm1(x)
        
        q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float("-inf"))
        
        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        attn_output = self.output(attn_output)
        
        x = residual + self.dropout(attn_output)
        
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + self.dropout(x)
        
        return x


class SmallTransformer(nn.Module):
    """
    完整的小型 Transformer 模型，用于验证 LoRA 功能。
    """
    
    def __init__(
        self,
        vocab_size: int = 1000,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        ff_dim: int = 128,
        max_seq_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
        
        self.layers = nn.ModuleList([
            SmallTransformerBlock(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        self.max_seq_len = max_seq_len
    
    def forward(self, input_ids: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        
        x = self.embedding(input_ids) + self.pos_embedding[:, :seq_len, :]
        x = self.dropout(x)
        
        for layer in self.layers:
            x = layer(x, mask)
        
        x = self.norm(x)
        logits = self.lm_head(x)
        
        return logits
