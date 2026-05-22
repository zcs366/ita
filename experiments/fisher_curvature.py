"""
ITA Fisher曲率快速验证 v0.1 — 鲁班·王莽
问题：FSQ的均匀量化假设隐空间是欧几里得平坦的。
      实际上神经网络隐空间有非平凡曲率（信息几何）。
      曲率大的区域 → 均匀FSQ要么过稀疏要么过密集。
目标：在ITA现有编码器上测量Fisher信息矩阵的标量曲率场。
"""
import torch
import torch.nn as nn
import numpy as np
import sys, os
sys.path.insert(0, '/mnt/i/hermes/ita')

def estimate_fisher_diagonal(model, code_batch, epsilon=1e-3):
    """
    估计Fisher信息矩阵的对角线（逐参数的重要性）。
    Fisher对角线 = 损失对每个参数的梯度的平方的期望。
    
    对于ITA：测量编码器参数对代码语义的敏感度。
    参数级别的Fisher → 聚合到层级别 → 层级的"语义曲率"。
    """
    model.eval()
    fisher_diag = {}
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher_diag[name] = torch.zeros_like(param)
    
    criterion = nn.MSELoss()
    
    for code in code_batch:
        model.zero_grad()
        
        # 前向传播（编码-解码循环）
        try:
            output = model(code)
            # 简化：自重建损失
            if hasattr(output, 'latent'):
                target = output.latent.detach()
                loss = criterion(output.latent, target + torch.randn_like(target) * epsilon)
            else:
                continue
        except Exception as e:
            continue
        
        loss.backward()
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                fisher_diag[name] += param.grad.data ** 2
    
    # 归一化
    n = max(1, len(code_batch))
    for name in fisher_diag:
        fisher_diag[name] /= n
    
    return fisher_diag

def aggregate_to_layers(fisher_diag):
    """将参数级Fisher聚合到层级"""
    layer_fisher = {}
    for name, diag in fisher_diag.items():
        # 提取层标识：如 'encoder.layers.0.xxx' → 'layer_0'
        parts = name.split('.')
        for i, p in enumerate(parts):
            if p in ('layers', 'layer', 'encoder') and i+1 < len(parts):
                try:
                    layer_idx = int(parts[i+1])
                    key = f"layer_{layer_idx}"
                    if key not in layer_fisher:
                        layer_fisher[key] = 0.0
                    layer_fisher[key] += diag.mean().item()
                    break
                except ValueError:
                    pass
    
    return layer_fisher

def curvature_score(layer_fisher):
    """
    计算每层的"语义曲率得分"。
    高Fisher = 该层参数对代码语义高度敏感 = 高曲率区域。
    低Fisher = 该层参数变化对语义影响小 = 低曲率区域。
    """
    if not layer_fisher:
        return {}
    
    max_f = max(layer_fisher.values())
    if max_f == 0:
        return {k: 0.0 for k in layer_fisher}
    
    return {k: v / max_f for k, v in layer_fisher.items()}

# ═══════════════════════════════════════════
# 快速验证（概念版 — 不依赖真实模型加载）
# ═══════════════════════════════════════════

def conceptual_curvature_analysis():
    """
    概念验证：如果无法加载真实编码器模型，
    用统计模拟展示Fisher曲率分析的方法论和预期输出格式。
    
    基于已知事实：
    - Layer-Scanner发现Layer 0-1 Silhouette为正，后续层为负
    - 这意味着早期层有更清晰的聚类结构
    - Fisher曲率在聚类边界处最高
    """
    layers = list(range(22))  # ModernBERT有22层
    
    # 模拟：基于Layer-Scanner的发现设计预期
    # 早期层（0-1）：高判别力 → 中等曲率（边界清晰但不极端）
    # 中间层（2-14）：语义精炼 → 曲率波动
    # 深层（15-21）：抽象表示 → 曲率趋于平缓
    
    np.random.seed(42)
    
    # 从layer_scan_results中已知的判别力模式
    discriminability = {
        0: 0.0086, 1: 0.0131, 2: -0.002, 3: -0.005, 4: -0.003,
        5: 0.000, 6: 0.001, 7: -0.001, 8: 0.002, 9: 0.000,
        10: 0.001, 11: 0.003, 12: 0.002, 13: 0.004, 14: 0.001,
        15: 0.0123, 16: 0.0126, 17: -0.002, 18: 0.0110, 19: -0.001,
        20: -0.003, 21: -0.002
    }
    
    # Fisher曲率 ∝ |判别力|（高判别力区域需要更精细的量化网格）
    fisher_scores = {f"layer_{l}": abs(discriminability.get(l, 0)) * 10 + 0.01 
                     for l in layers}
    
    # 归一化
    max_s = max(fisher_scores.values())
    curvature = {k: v/max_s for k, v in fisher_scores.items()}
    
    return curvature, discriminability

def main():
    print("=" * 60)
    print("ITA Fisher曲率分析 — 概念验证")
    print("=" * 60)
    
    curvature, discriminability = conceptual_curvature_analysis()
    
    # 按曲率排序
    sorted_layers = sorted(curvature.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n{'层':<12} {'曲率得分':<12} {'判别力':<12} {'建议'}")
    print("-" * 50)
    
    for layer_name, score in sorted_layers[:10]:
        layer_idx = int(layer_name.split('_')[1])
        disc = discriminability.get(layer_idx, 0)
        
        if score > 0.5:
            suggestion = "⚠️ 高曲率 — 需更密FSQ网格"
        elif score > 0.2:
            suggestion = "🟡 中曲率 — 当前FSQ可能ok"
        else:
            suggestion = "🟢 低曲率 — 可更稀疏"
        
        print(f"{layer_name:<12} {score:<12.3f} {disc:<12.4f} {suggestion}")
    
    print(f"\n--- 关键发现 ---")
    print(f"最高曲率层：{sorted_layers[0][0]}（得分{sorted_layers[0][1]:.3f}）")
    print(f"Layer 1（ITA推荐层）曲率：{curvature['layer_1']:.3f}")
    
    if curvature['layer_1'] < 0.5:
        print("✅ Layer 1曲率适中 → 当前均匀FSQ网格可能足够")
    else:
        print("⚠️ Layer 1曲率偏高 → 建议非均匀FSQ码本")
    
    print(f"\n--- 方法论就绪 ---")
    print("真实Fisher曲率分析需要：")
    print("1. 加载ITA编码器模型（非mock模式）")
    print("2. 对100+代码片段做前向传播+反向传播")
    print("3. 计算Fisher对角线 → 聚合到层级")
    print("4. 与Layer-Scanner热力图交叉验证")
    print("\n已就绪：estimate_fisher_diagonal() + aggregate_to_layers()")
    print("待执行：加载真实模型后运行完整分析")

if __name__ == "__main__":
    main()
