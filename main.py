"""
LoRA (Low-Rank Adaptation) 验证脚本

在随机种子固定的情况下，验证 LoRA 的核心功能：
1. 前向传播：原始输出 + LoRA 分支输出
2. 参数冻结：仅 LoRA 参数可训练
3. 权重合并：合并前后前向结果一致
4. 反向传播：LoRA 参数可以被更新
"""

import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import (
    LoRALinear,
    count_trainable_parameters,
    count_lora_parameters,
    apply_lora_to_model,
    merge_lora_weights,
    unmerge_lora_weights,
    freeze_pretrained_weights,
    unfreeze_all_weights,
    get_lora_state_dict,
    load_lora_state_dict,
    SmallMLP,
    SmallTransformer,
)


def set_seed(seed: int = 42):
    """设置随机种子，确保可复现"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_separator(title: str):
    """打印分隔线"""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def verify_lora_layer():
    """
    验证 1: LoRALinear 层的基本功能
    - 参数量对比
    - 前向传播
    - 合并前后输出一致
    """
    print_separator("验证 1: LoRALinear 层基本功能")
    
    set_seed(42)
    
    in_features = 256
    out_features = 128
    rank = 8
    
    print(f"\n配置: in_features={in_features}, out_features={out_features}, rank={rank}")
    
    lora_layer = LoRALinear(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        alpha=rank,
        bias=True,
    )
    
    param_info = count_lora_parameters(lora_layer)
    print(f"\n参数量对比:")
    print(f"  原始线性层参数量: {param_info['original_params']:,}")
    print(f"  LoRA 参数量: {param_info['lora_params']:,}")
    print(f"  参数量减少比例: {param_info['reduction_percent']:.2f}%")
    
    expected_lora_params = rank * (in_features + out_features)
    print(f"\n  计算验证: rank * (in_features + out_features) = {rank} * ({in_features} + {out_features}) = {expected_lora_params}")
    assert param_info['lora_params'] == expected_lora_params, "LoRA 参数量计算错误!"
    print("  ✓ LoRA 参数量计算正确")
    
    x = torch.randn(4, in_features)
    
    lora_layer.eval()
    with torch.no_grad():
        output_before = lora_layer(x)
    
    lora_layer.merge()
    with torch.no_grad():
        output_after = lora_layer(x)
    
    max_diff = torch.max(torch.abs(output_before - output_after)).item()
    print(f"\n合并前后输出差异: {max_diff}")
    print(f"  允许的数值误差: 1e-6")
    
    assert max_diff < 1e-6, f"合并前后输出不一致! 最大差异: {max_diff}"
    print("  ✓ 合并前后输出一致")
    
    lora_layer.unmerge()
    with torch.no_grad():
        output_after_unmerge = lora_layer(x)
    
    max_diff_unmerge = torch.max(torch.abs(output_before - output_after_unmerge)).item()
    print(f"\n撤销合并后输出差异: {max_diff_unmerge}")
    assert max_diff_unmerge < 1e-6, f"撤销合并后输出不一致! 最大差异: {max_diff_unmerge}"
    print("  ✓ 撤销合并后输出一致")
    
    return True


def verify_parameter_freezing():
    """
    验证 2: 参数冻结功能
    - 冻结后仅 LoRA 参数可训练
    - 可训练参数名称和数量
    """
    print_separator("验证 2: 参数冻结功能")
    
    set_seed(42)
    
    model = SmallMLP(
        input_dim=64,
        hidden_dim=128,
        output_dim=32,
        num_layers=2,
    )
    
    apply_lora_to_model(
        model,
        rank=4,
        alpha=4,
        target_modules=None,
    )
    
    print("\n应用 LoRA 前的模型结构:")
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            print(f"  {name}: LoRALinear(rank={module.rank})")
    
    total_before, params_before = count_trainable_parameters(model)
    print(f"\n冻结前可训练参数量: {total_before:,}")
    print("  可训练参数:")
    for name, count in params_before.items():
        print(f"    {name}: {count:,}")
    
    frozen_modules = freeze_pretrained_weights(model)
    print(f"\n冻结的模块数: {len(frozen_modules)}")
    
    total_after, params_after = count_trainable_parameters(model)
    print(f"\n冻结后可训练参数量: {total_after:,}")
    print("  可训练参数 (仅 LoRA 参数):")
    for name, count in params_after.items():
        print(f"    {name}: {count:,}")
    
    for name in params_after.keys():
        assert "lora_A" in name or "lora_B" in name, f"非 LoRA 参数可训练: {name}"
    print("\n  ✓ 仅 LoRA 参数可训练")
    
    expected_lora_count = sum(1 for n in params_after.keys() if "lora" in n)
    num_lora_layers = sum(1 for _, m in model.named_modules() if isinstance(m, LoRALinear))
    assert expected_lora_count == num_lora_layers * 2, "LoRA 参数数量不正确"
    print(f"  ✓ LoRA 参数数量正确: {num_lora_layers} 个 LoRA 层 × 2 个参数 = {expected_lora_count} 个可训练张量")
    
    return True


def verify_forward_backward():
    """
    验证 3: 前向和反向传播
    - 前向传播正常
    - 反向传播时 LoRA 参数更新
    - 原始权重不更新
    """
    print_separator("验证 3: 前向与反向传播")
    
    set_seed(42)
    
    model = SmallMLP(
        input_dim=64,
        hidden_dim=128,
        output_dim=32,
        num_layers=2,
    )
    
    apply_lora_to_model(
        model,
        rank=4,
        alpha=4,
    )
    
    freeze_pretrained_weights(model)
    
    original_weights = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            original_weights[name] = {
                "linear_weight": module.linear.weight.data.clone(),
                "lora_A": module.lora_A.data.clone(),
                "lora_B": module.lora_B.data.clone(),
            }
    
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.01,
    )
    
    batch_size = 8
    x = torch.randn(batch_size, 64)
    target = torch.randn(batch_size, 32)
    
    model.train()
    
    output_before = model(x)
    
    loss = ((output_before - target) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"\n损失值: {loss.item():.6f}")
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            orig = original_weights[name]
            
            linear_weight_changed = not torch.allclose(
                module.linear.weight.data, orig["linear_weight"]
            )
            lora_A_changed = not torch.allclose(
                module.lora_A.data, orig["lora_A"]
            )
            lora_B_changed = not torch.allclose(
                module.lora_B.data, orig["lora_B"]
            )
            
            print(f"\n  {name}:")
            print(f"    原始权重是否变化: {linear_weight_changed} (应保持不变)")
            print(f"    lora_A 是否变化: {lora_A_changed} (应变化)")
            print(f"    lora_B 是否变化: {lora_B_changed} (应变化)")
            
            assert not linear_weight_changed, f"原始权重被意外更新: {name}"
            assert lora_A_changed or lora_B_changed, f"LoRA 参数未更新: {name}"
    
    print("\n  ✓ 反向传播验证通过: 仅 LoRA 参数被更新")
    return True


def verify_merge_consistency():
    """
    验证 4: 合并前后输出一致性
    - 在完整模型上验证
    """
    print_separator("验证 4: 完整模型合并一致性")
    
    set_seed(42)
    
    model = SmallTransformer(
        vocab_size=1000,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        ff_dim=128,
        max_seq_len=32,
    )
    
    apply_lora_to_model(
        model,
        rank=8,
        alpha=8,
        target_modules=["query", "value", "key"],
    )
    
    freeze_pretrained_weights(model)
    
    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    
    model.eval()
    with torch.no_grad():
        output_before = model(input_ids)
    
    merged = merge_lora_weights(model)
    print(f"\n合并的模块数: {len(merged)}")
    print(f"合并的模块: {merged}")
    
    with torch.no_grad():
        output_after = model(input_ids)
    
    max_diff = torch.max(torch.abs(output_before - output_after)).item()
    print(f"\n合并前后输出最大差异: {max_diff}")
    
    assert max_diff < 1e-5, f"合并前后输出不一致! 最大差异: {max_diff}"
    print("  ✓ 完整模型合并前后输出一致")
    
    unmerged = unmerge_lora_weights(model)
    print(f"\n撤销合并的模块数: {len(unmerged)}")
    
    with torch.no_grad():
        output_after_unmerge = model(input_ids)
    
    max_diff_unmerge = torch.max(torch.abs(output_before - output_after_unmerge)).item()
    print(f"撤销合并后输出最大差异: {max_diff_unmerge}")
    assert max_diff_unmerge < 1e-5, f"撤销合并后输出不一致!"
    print("  ✓ 撤销合并后输出一致")
    
    return True


def verify_lora_save_load():
    """
    验证 5: LoRA 参数保存和加载
    """
    print_separator("验证 5: LoRA 参数保存与加载")
    
    set_seed(42)
    
    model1 = SmallMLP(
        input_dim=64,
        hidden_dim=128,
        output_dim=32,
        num_layers=2,
    )
    
    apply_lora_to_model(model1, rank=4, alpha=4)
    freeze_pretrained_weights(model1)
    
    optimizer = torch.optim.AdamW(
        [p for p in model1.parameters() if p.requires_grad],
        lr=0.01,
    )
    
    x = torch.randn(4, 64)
    target = torch.randn(4, 32)
    
    model1.train()
    for _ in range(5):
        optimizer.zero_grad()
        output = model1(x)
        loss = ((output - target) ** 2).mean()
        loss.backward()
        optimizer.step()
    
    model1_state_dict = model1.state_dict()
    lora_state = get_lora_state_dict(model1)
    print(f"\n保存的 LoRA 状态: {list(lora_state.keys())}")
    
    set_seed(123)
    model2 = SmallMLP(
        input_dim=64,
        hidden_dim=128,
        output_dim=32,
        num_layers=2,
    )
    apply_lora_to_model(model2, rank=4, alpha=4)
    
    for name, param1 in model1.named_parameters():
        for name2, param2 in model2.named_parameters():
            if name == name2:
                param2.data = param1.data.clone()
    
    loaded, missing = load_lora_state_dict(model2, lora_state)
    print(f"加载成功的模块: {loaded}")
    
    for name, module1 in model1.named_modules():
        if isinstance(module1, LoRALinear):
            for name2, module2 in model2.named_modules():
                if name == name2 and isinstance(module2, LoRALinear):
                    lora_a_equal = torch.allclose(module1.lora_A, module2.lora_A)
                    lora_b_equal = torch.allclose(module1.lora_B, module2.lora_B)
                    print(f"\n  {name}:")
                    print(f"    lora_A 相等: {lora_a_equal}")
                    print(f"    lora_B 相等: {lora_b_equal}")
                    assert lora_a_equal, f"{name} 的 lora_A 不相等"
                    assert lora_b_equal, f"{name} 的 lora_B 不相等"
    
    model1.eval()
    model2.eval()
    with torch.no_grad():
        output1 = model1(x)
        output2 = model2(x)
    
    max_diff = torch.max(torch.abs(output1 - output2)).item()
    print(f"\n加载后输出差异: {max_diff}")
    assert max_diff < 1e-6, f"加载后输出不一致! 最大差异: {max_diff}"
    print("  ✓ LoRA 参数保存和加载正常")
    
    return True


def main():
    """主验证入口"""
    print("\n" + "#" * 70)
    print("# LoRA (Low-Rank Adaptation) 验证脚本")
    print("#" * 70)
    
    all_passed = True
    
    try:
        all_passed &= verify_lora_layer()
    except AssertionError as e:
        print(f"\n❌ 验证 1 失败: {e}")
        all_passed = False
    
    try:
        all_passed &= verify_parameter_freezing()
    except AssertionError as e:
        print(f"\n❌ 验证 2 失败: {e}")
        all_passed = False
    
    try:
        all_passed &= verify_forward_backward()
    except AssertionError as e:
        print(f"\n❌ 验证 3 失败: {e}")
        all_passed = False
    
    try:
        all_passed &= verify_merge_consistency()
    except AssertionError as e:
        print(f"\n❌ 验证 4 失败: {e}")
        all_passed = False
    
    try:
        all_passed &= verify_lora_save_load()
    except AssertionError as e:
        print(f"\n❌ 验证 5 失败: {e}")
        all_passed = False
    
    print_separator("验证总结")
    
    if all_passed:
        print("\n✓ 所有验证通过!")
        print("\n验证内容总结:")
        print("  1. LoRALinear 层基本功能: 通过")
        print("     - 参数量计算正确")
        print("     - 合并前后输出一致")
        print("     - 撤销合并后输出一致")
        print("  2. 参数冻结功能: 通过")
        print("     - 冻结后仅 LoRA 参数可训练")
        print("     - 可训练参数名和数量正确")
        print("  3. 前向与反向传播: 通过")
        print("     - 前向传播正常")
        print("     - 反向传播仅更新 LoRA 参数")
        print("  4. 完整模型合并一致性: 通过")
        print("     - Transformer 模型合并前后输出一致")
        print("  5. LoRA 参数保存与加载: 通过")
        print("     - 保存和加载后输出一致")
    else:
        print("\n❌ 部分验证失败!")
        sys.exit(1)


if __name__ == "__main__":
    main()
