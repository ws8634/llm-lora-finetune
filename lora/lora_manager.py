from typing import List, Dict, Optional, Union, Callable
import torch
import torch.nn as nn

from .lora_linear import LoRALinear


def mark_only_lora_as_trainable(
    model: nn.Module,
    bias: str = "none",
) -> List[str]:
    """
    冻结模型中除 LoRA 参数外的所有参数，仅标记 LoRA 参数为可训练。
    
    Args:
        model: 包含 LoRALinear 层的模型
        bias: 偏差处理策略:
            - "none": 所有偏差都冻结
            - "all": 所有偏差都可训练
            - "lora_only": 仅 LoRA 相关的偏差可训练
    
    Returns:
        可训练参数名的列表
    """
    trainable_params = []
    
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad_(True)
            trainable_params.append(name)
        elif bias == "all" and "bias" in name:
            param.requires_grad_(True)
            trainable_params.append(name)
        elif bias == "lora_only" and "lora" in name and "bias" in name:
            param.requires_grad_(True)
            trainable_params.append(name)
        else:
            param.requires_grad_(False)
    
    return trainable_params


class LoRAManager:
    """
    LoRA 管理器，用于在模型中批量应用、管理和合并 LoRA 层。
    
    主要功能:
    1. 自动扫描模型中的线性层并用 LoRALinear 包装
    2. 支持按模块名/类型过滤目标层
    3. 统一管理冻结/解冻
    4. 批量合并/撤销合并 LoRA 权重
    5. 统计参数量
    
    Example:
        >>> model = MyTransformer()
        >>> lora_manager = LoRAManager(
        ...     model,
        ...     r=8,
        ...     alpha=16,
        ...     target_modules=["q_proj", "v_proj"],
        ... )
        >>> lora_manager.apply_lora()
        >>> trainable_params = lora_manager.mark_only_lora_as_trainable()
        >>> # ... 训练 ...
        >>> lora_manager.merge()  # 推理前合并
    """
    
    def __init__(
        self,
        model: nn.Module,
        r: int = 8,
        alpha: int = 16,
        lora_dropout: float = 0.0,
        target_modules: Optional[List[str]] = None,
        exclude_modules: Optional[List[str]] = None,
        merge_weights: bool = False,
    ):
        """
        初始化 LoRA 管理器。
        
        Args:
            model: 要应用 LoRA 的模型
            r: LoRA 秩，越小参数量越少
            alpha: LoRA 缩放因子
            lora_dropout: LoRA 分支的 dropout 概率
            target_modules: 目标模块名列表（支持部分匹配）。
                例如 ["q_proj", "v_proj"] 会匹配所有包含这些字符串的模块。
                如果为 None，则匹配所有 nn.Linear 层。
            exclude_modules: 排除模块名列表（支持部分匹配）
            merge_weights: 是否在应用时就合并权重
        """
        self.model = model
        self.r = r
        self.alpha = alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.exclude_modules = exclude_modules or []
        self.merge_weights = merge_weights
        
        self._original_linear_layers: Dict[str, nn.Linear] = {}
        self._lora_layers: Dict[str, LoRALinear] = {}
        self._applied = False
    
    def _is_target_module(self, name: str, module: nn.Module) -> bool:
        """
        判断模块是否为目标模块。
        
        Args:
            name: 模块全名
            module: 模块实例
        
        Returns:
            是否为目标模块
        """
        if not isinstance(module, nn.Linear):
            return False
        
        for exclude in self.exclude_modules:
            if exclude in name:
                return False
        
        if self.target_modules is None:
            return True
        
        for target in self.target_modules:
            if target in name:
                return True
        
        return False
    
    def apply_lora(self) -> Dict[str, LoRALinear]:
        """
        遍历模型，将目标线性层替换为 LoRALinear 包装层。
        
        Returns:
            替换后的 LoRA 层字典 {模块名: LoRALinear 实例}
        """
        if self._applied:
            return self._lora_layers
        
        for name, module in list(self.model.named_modules()):
            if self._is_target_module(name, module):
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                
                parent = self.model
                if parent_name:
                    parent = dict(self.model.named_modules())[parent_name]
                
                self._original_linear_layers[name] = module
                
                lora_layer = LoRALinear(
                    linear_layer=module,
                    r=self.r,
                    alpha=self.alpha,
                    lora_dropout=self.lora_dropout,
                    merge_weights=self.merge_weights,
                )
                
                setattr(parent, child_name, lora_layer)
                self._lora_layers[name] = lora_layer
        
        self._applied = True
        return self._lora_layers
    
    def remove_lora(self) -> None:
        """
        移除所有 LoRA 层，恢复原始线性层。
        
        注意: 此操作会丢弃所有 LoRA 训练的参数。
        如果需要保留训练结果，请先使用 get_lora_params() 保存。
        """
        if not self._applied:
            return
        
        for name, original_layer in self._original_linear_layers.items():
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            
            parent = self.model
            if parent_name:
                parent = dict(self.model.named_modules())[parent_name]
            
            setattr(parent, child_name, original_layer)
        
        self._lora_layers.clear()
        self._applied = False
    
    def mark_only_lora_as_trainable(self, bias: str = "none") -> List[str]:
        """
        冻结模型中除 LoRA 参数外的所有参数。
        
        Args:
            bias: 偏差处理策略: "none", "all", "lora_only"
        
        Returns:
            可训练参数名列表
        """
        return mark_only_lora_as_trainable(self.model, bias=bias)
    
    def get_trainable_parameters(self) -> List[str]:
        """
        获取当前所有可训练的参数名。
        
        Returns:
            可训练参数名列表
        """
        return [name for name, param in self.model.named_parameters() if param.requires_grad]
    
    def count_trainable_parameters(self) -> Dict[str, int]:
        """
        统计可训练参数数量。
        
        Returns:
            包含 count (数量) 和 elements (元素数) 的字典
        """
        count = 0
        elements = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                count += 1
                elements += param.numel()
        return {"count": count, "elements": elements}
    
    def merge(self) -> None:
        """
        合并所有 LoRA 层的权重到原线性层。
        
        合并后，推理时只需执行普通线性层前向传播，
        无需额外计算 LoRA 分支。
        """
        for lora_layer in self._lora_layers.values():
            lora_layer.merge()
    
    def unmerge(self) -> None:
        """
        撤销所有 LoRA 层的权重合并。
        """
        for lora_layer in self._lora_layers.values():
            lora_layer.unmerge()
    
    def get_lora_params(self) -> Dict[str, Dict]:
        """
        获取所有 LoRA 层的参数（用于保存）。
        
        Returns:
            {模块名: LoRA参数字典}
        """
        params = {}
        for name, lora_layer in self._lora_layers.items():
            params[name] = lora_layer.get_lora_params()
        return params
    
    def load_lora_params(self, params: Dict[str, Dict]) -> None:
        """
        加载 LoRA 参数。
        
        Args:
            params: {模块名: LoRA参数字典}
        """
        for name, param_dict in params.items():
            if name in self._lora_layers:
                self._lora_layers[name].load_lora_params(param_dict)
    
    def count_parameters(self) -> Dict[str, Union[int, float]]:
        """
        统计整个模型的参数量。
        
        Returns:
            包含 total, original, lora, lora_ratio 的参数量统计
        """
        total_original = 0
        total_lora = 0
        
        for lora_layer in self._lora_layers.values():
            stats = lora_layer.count_parameters()
            total_original += stats["original"]
            total_lora += stats["lora"]
        
        for name, param in self.model.named_parameters():
            is_lora_param = False
            for lora_name in self._lora_layers:
                if lora_name in name and ("lora_A" in name or "lora_B" in name):
                    is_lora_param = True
                    break
            if not is_lora_param:
                in_lora_layer = False
                for lora_name in self._lora_layers:
                    if name.startswith(lora_name) and "lora" not in name:
                        in_lora_layer = True
                        break
        
        return {
            "total_lora_params": total_lora,
            "total_original_params": total_original,
            "lora_ratio": total_lora / total_original if total_original > 0 else 0.0,
            "num_lora_layers": len(self._lora_layers),
            "r": self.r,
            "alpha": self.alpha,
        }
    
    @property
    def lora_layers(self) -> Dict[str, LoRALinear]:
        """获取所有 LoRA 层"""
        return self._lora_layers.copy()
    
    @property
    def applied(self) -> bool:
        """返回 LoRA 是否已应用到模型"""
        return self._applied
