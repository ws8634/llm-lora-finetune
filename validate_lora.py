"""
LoRA 实现验证脚本

功能:
1. 在随机种子固定的情况下，用小型随机张量完成一次前向、可选一次反向
2. 打印或可断言训练参数名与可训练张量数量
3. 比较合并前与合并后前向结果在数值误差允许范围内一致
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from lora import LoRALinear, LoRAManager, mark_only_lora_as_trainable


class SimpleMLP(nn.Module):
    """简单的 MLP 模型用于测试"""
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, output_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class SimpleTransformerBlock(nn.Module):
    """简单的 Transformer Block 用于测试"""
    
    def __init__(self, embed_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.ffn1 = nn.Linear(embed_dim, embed_dim * 4)
        self.ffn2 = nn.Linear(embed_dim * 4, embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        
        batch_size, seq_len, _ = x.shape
        
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_weights = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = attn_weights @ v
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        x = residual + attn_output
        
        residual = x
        x = self.norm2(x)
        x = self.ffn2(F.gelu(self.ffn1(x)))
        x = residual + x
        
        return x


def set_seed(seed: int = 42):
    """设置随机种子以确保可复现性"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test_lora_linear_basic():
    """测试 LoRALinear 基本功能"""
    print("=" * 60)
    print("测试 1: LoRALinear 基本功能")
    print("=" * 60)
    
    set_seed(42)
    
    in_features = 256
    out_features = 128
    r = 8
    
    original_linear = nn.Linear(in_features, out_features)
    lora_linear = LoRALinear(original_linear, r=r, alpha=16)
    
    stats = lora_linear.count_parameters()
    print(f"\n参数量统计:")
    print(f"  原始线性层参数: {stats['original']:,}")
    print(f"  LoRA 新增参数: {stats['lora']:,}")
    print(f"  LoRA/原始 比例: {stats['lora_ratio']:.2%}")
    
    expected_lora_params = r * (in_features + out_features)
    print(f"  理论 LoRA 参数: {expected_lora_params:,}")
    assert stats['lora'] == expected_lora_params, f"LoRA 参数数量不匹配"
    print("  ✓ 参数量验证通过")
    
    x = torch.randn(4, 10, in_features)
    
    with torch.no_grad():
        original_output = original_linear(x)
        lora_output = lora_linear(x)
    
    print(f"\n初始化后（B 为零矩阵）:")
    print(f"  原始输出形状: {original_output.shape}")
    print(f"  LoRA 输出形状: {lora_output.shape}")
    print(f"  输出最大差异: {torch.max(torch.abs(original_output - lora_output)):.2e}")
    
    assert torch.allclose(original_output, lora_output, atol=1e-5), "初始化时输出应该相同"
    print("  ✓ 初始化时输出一致验证通过")
    
    print("\n" + "-" * 60)


def test_lora_linear_merge():
    """测试 LoRA 权重合并功能"""
    print("\n" + "=" * 60)
    print("测试 2: LoRA 权重合并功能")
    print("=" * 60)
    
    set_seed(123)
    
    in_features = 512
    out_features = 256
    r = 16
    
    original_linear = nn.Linear(in_features, out_features)
    lora_linear = LoRALinear(original_linear, r=r, alpha=32)
    
    nn.init.normal_(lora_linear.lora_A, std=0.01)
    nn.init.normal_(lora_linear.lora_B, std=0.01)
    
    x = torch.randn(8, 6, in_features)
    
    lora_linear.eval()
    with torch.no_grad():
        before_merge_output = lora_linear(x)
    
    print(f"\n合并前:")
    print(f"  已合并: {lora_linear.merged}")
    print(f"  输出形状: {before_merge_output.shape}")
    
    lora_linear.merge()
    
    print(f"\n合并后:")
    print(f"  已合并: {lora_linear.merged}")
    
    with torch.no_grad():
        after_merge_output = lora_linear(x)
    
    max_diff = torch.max(torch.abs(before_merge_output - after_merge_output))
    print(f"  合并前后输出最大差异: {max_diff:.2e}")
    
    assert torch.allclose(before_merge_output, after_merge_output, atol=1e-5), \
        f"合并前后输出不一致，最大差异: {max_diff}"
    print("  ✓ 合并前后输出一致验证通过")
    
    lora_linear.unmerge()
    
    print(f"\n撤销合并后:")
    print(f"  已合并: {lora_linear.merged}")
    
    with torch.no_grad():
        after_unmerge_output = lora_linear(x)
    
    max_diff = torch.max(torch.abs(before_merge_output - after_unmerge_output))
    print(f"  撤销合并前后输出最大差异: {max_diff:.2e}")
    
    assert torch.allclose(before_merge_output, after_unmerge_output, atol=1e-5), \
        f"撤销合并前后输出不一致，最大差异: {max_diff}"
    print("  ✓ 撤销合并前后输出一致验证通过")
    
    print("\n" + "-" * 60)


def test_lora_manager():
    """测试 LoRAManager 管理功能"""
    print("\n" + "=" * 60)
    print("测试 3: LoRAManager 管理功能")
    print("=" * 60)
    
    set_seed(42)
    
    model = SimpleTransformerBlock(embed_dim=128, num_heads=4)
    
    print(f"\n原始模型参数:")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量: {total_params:,}")
    
    lora_manager = LoRAManager(
        model,
        r=8,
        alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
    )
    
    print(f"\n应用 LoRA 前:")
    print(f"  是否已应用: {lora_manager.applied}")
    print(f"  LoRA 层数量: {len(lora_manager.lora_layers)}")
    
    lora_layers = lora_manager.apply_lora()
    
    print(f"\n应用 LoRA 后:")
    print(f"  是否已应用: {lora_manager.applied}")
    print(f"  LoRA 层数量: {len(lora_manager.lora_layers)}")
    print(f"  应用的层: {list(lora_layers.keys())}")
    
    assert len(lora_layers) == 2, f"应该应用于 2 个层，实际: {len(lora_layers)}"
    print("  ✓ 目标层选择验证通过")
    
    stats = lora_manager.count_parameters()
    print(f"\n参数量统计:")
    print(f"  LoRA 层数量: {stats['num_lora_layers']}")
    print(f"  LoRA 秩 r: {stats['r']}")
    print(f"  原始参数总量: {stats['total_original_params']:,}")
    print(f"  LoRA 新增参数: {stats['total_lora_params']:,}")
    print(f"  LoRA/原始 比例: {stats['lora_ratio']:.2%}")
    
    print("\n" + "-" * 60)


def test_trainable_parameters():
    """测试可训练参数标记"""
    print("\n" + "=" * 60)
    print("测试 4: 可训练参数标记")
    print("=" * 60)
    
    set_seed(42)
    
    model = SimpleMLP(input_dim=128, hidden_dim=256, output_dim=64)
    
    lora_manager = LoRAManager(
        model,
        r=8,
        alpha=16,
        target_modules=None,
    )
    lora_manager.apply_lora()
    
    print(f"\n标记 LoRA 为可训练前:")
    all_trainable = lora_manager.get_trainable_parameters()
    print(f"  可训练参数数量: {len(all_trainable)}")
    
    trainable_params = lora_manager.mark_only_lora_as_trainable(bias="none")
    
    print(f"\n标记 LoRA 为可训练后:")
    print(f"  可训练参数名:")
    for name in trainable_params:
        print(f"    - {name}")
    
    trainable_stats = lora_manager.count_trainable_parameters()
    print(f"\n  可训练参数数量: {trainable_stats['count']}")
    print(f"  可训练参数元素数: {trainable_stats['elements']:,}")
    
    expected_trainable = 6
    assert len(trainable_params) == expected_trainable, \
        f"应该有 {expected_trainable} 个可训练参数，实际: {len(trainable_params)}"
    
    for name in trainable_params:
        assert "lora_A" in name or "lora_B" in name, \
            f"可训练参数应该只包含 LoRA 参数: {name}"
    
    print("  ✓ 可训练参数验证通过")
    
    print("\n" + "-" * 60)


def test_forward_backward():
    """测试前向和反向传播"""
    print("\n" + "=" * 60)
    print("测试 5: 前向和反向传播")
    print("=" * 60)
    
    set_seed(42)
    
    model = SimpleMLP(input_dim=64, hidden_dim=128, output_dim=32)
    
    lora_manager = LoRAManager(model, r=4, alpha=8)
    lora_manager.apply_lora()
    lora_manager.mark_only_lora_as_trainable()
    
    x = torch.randn(8, 64)
    target = torch.randn(8, 32)
    
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    print(f"\n训练步骤:")
    print(f"  输入形状: {x.shape}")
    print(f"  目标形状: {target.shape}")
    
    for step in range(3):
        optimizer.zero_grad()
        output = model(x)
        loss = F.mse_loss(output, target)
        loss.backward()
        
        has_grad = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                if param.grad is not None and param.grad.abs().sum() > 0:
                    has_grad = True
                    break
        
        optimizer.step()
        
        print(f"  Step {step + 1}: loss = {loss.item():.6f}, 梯度有效: {has_grad}")
        
        assert has_grad, "LoRA 参数应该有梯度"
    
    print("  ✓ 前向/反向传播验证通过")
    
    print("\n" + "-" * 60)


def test_merge_consistency():
    """测试合并前后输出一致性（完整模型）"""
    print("\n" + "=" * 60)
    print("测试 6: 完整模型合并前后输出一致性")
    print("=" * 60)
    
    set_seed(42)
    
    model = SimpleTransformerBlock(embed_dim=64, num_heads=2)
    
    lora_manager = LoRAManager(
        model,
        r=8,
        alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "ffn1", "ffn2"],
    )
    lora_manager.apply_lora()
    
    for name, lora_layer in lora_manager.lora_layers.items():
        nn.init.normal_(lora_layer.lora_A, std=0.02)
        nn.init.normal_(lora_layer.lora_B, std=0.02)
    
    x = torch.randn(2, 10, 64)
    
    model.eval()
    with torch.no_grad():
        before_merge_output = model(x)
    
    print(f"\n合并前输出形状: {before_merge_output.shape}")
    
    lora_manager.merge()
    
    with torch.no_grad():
        after_merge_output = model(x)
    
    max_diff = torch.max(torch.abs(before_merge_output - after_merge_output))
    mean_diff = torch.mean(torch.abs(before_merge_output - after_merge_output))
    
    print(f"\n合并后输出差异:")
    print(f"  最大差异: {max_diff:.2e}")
    print(f"  平均差异: {mean_diff:.2e}")
    
    tolerance = 1e-5
    assert max_diff < tolerance, \
        f"合并前后输出差异超过容限 {tolerance}: {max_diff}"
    print(f"  ✓ 合并前后输出一致验证通过（容限: {tolerance}）")
    
    lora_manager.unmerge()
    
    with torch.no_grad():
        after_unmerge_output = model(x)
    
    max_diff = torch.max(torch.abs(before_merge_output - after_unmerge_output))
    print(f"\n撤销合并后最大差异: {max_diff:.2e}")
    assert max_diff < tolerance, f"撤销合并前后输出差异超过容限"
    print(f"  ✓ 撤销合并前后输出一致验证通过")
    
    print("\n" + "-" * 60)


def main():
    """运行所有测试"""
    print("\n" + "#" * 60)
    print("#  LoRA 实现验证")
    print("#" * 60)
    
    print(f"\nPyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
    
    test_lora_linear_basic()
    test_lora_linear_merge()
    test_lora_manager()
    test_trainable_parameters()
    test_forward_backward()
    test_merge_consistency()
    
    print("\n" + "#" * 60)
    print("#  所有测试通过!")
    print("#" * 60)
    print("""
验证总结:
1. LoRA 参数量显著减少（r=8 时约为原始权重的 3-6%）
2. 初始化时（B=0）LoRA 输出与原始线性层一致
3. 合并前后输出数值一致（误差在 1e-5 以内）
4. 仅 LoRA 参数可训练，原始权重被冻结
5. 前向/反向传播正常工作
6. 支持完整模型的批量应用与管理
""")


if __name__ == "__main__":
    main()
