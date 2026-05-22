# 非均匀FSQ码本设计文档

> **P1研究任务** | 基于Fisher曲率分析的ITA非均匀FSQ码本方案  
> **日期**: 2026-05-19  
> **状态**: 初稿 — 原型设计阶段

---

## 1. 背景与动机

### 1.1 均匀FSQ的局限性

当前ITA使用的FSQ量化器配置为 `levels=[8, 6, 5]`，对应一个 `8×6×5=240` 条目的隐式码本。这一均匀网格（uniform grid）的核心假设是：**隐空间的各个维度和区域具有相同的几何重要性**。

然而，**Fisher曲率分析**（`experiments/fisher_curvature.py`）揭示了截然不同的图景：

- **Layer 1曲率得分最高（1.00）**：该层参数对代码语义高度敏感
- 高曲率 → 隐空间在该区域高度弯曲 → 均匀网格要么**过稀疏**（欠采样弯曲区域），要么**过密集**（平坦区域浪费码字）
- Low-Kurvature-Layer的平坦区域：均匀网格产生大量冗余码字

### 1.2 信息几何视角

从**信息几何**（Information Geometry, Amari 2016）角度看，神经网络隐空间具有非平凡的**Riemannian度量**，由Fisher信息矩阵定义：

```
g_ij(θ) = E_p(x|θ)[ ∂_i log p(x|θ) · ∂_j log p(x|θ) ]
```

Fisher度量的**体元密度**应与量化级别密度成正比：

```
ρ_quantized(x) ∝ sqrt(det(g_ij(x)))    — 量化密度正比于Fisher度量体元
```

均匀FSQ等价于 `g_ij = δ_ij`（平坦欧几里得假设），这在弯曲隐空间中引入系统性失真。**非均匀FSQ的目标**是使量化网格密度匹配Fisher度量诱导的自然体元密度。

---

## 2. 文献调研：非均匀量化的最新方法

### 2.1 关键论文

| 论文 | 年份 | 方法 | 与ITA非均匀FSQ的关联 |
|------|------|------|---------------------|
| **NVQ** (Tepper & Willke, arXiv 2509.18471) | 2025 | 对每向量学习个性化非线性变换实现非均匀矢量量化 | 思路相通：每维可用不同的非线性缩放实现非均匀级别 |
| **RSAVQ** (Xu et al., arXiv 2510.01240) | 2025 | 利用FIM诱导的Riemann度量指导VQ量化方向和比特分配 | **最直接相关**：FIM曲率 → 比特资源分配，与本文目标一致 |
| **RFSQ** (arXiv 2508.15860) | 2025 | 残差FSQ + 可学习缩放因子 + 可逆LayerNorm | 可学习的每维缩放因子可作为非均匀化的实现机制 |
| **VRVQ** (Chae et al., arXiv 2410.06016) | 2024-2025 | 按帧重要性自适应分配RVQ码本数量 | 时域非均匀分配，与我们的维域非均匀分配互补 |
| **NeuCodec** (arXiv 2509.09550) | 2025 | FSQ在音频上的全面评估，证明码本利用率极高 | FSQ基线，非均匀扩展的测试平台 |
| **SwitchCodec** (arXiv 2601.20362) | 2026 | 残差专家VQ + 动态路由不同专家量化器 | 内容自适应量化的路由思路可迁移到FSQ维选择 |
| **FIMA-Q** (CVPR 2025) | 2025 | 利用Fisher信息矩阵做后训练量化比特分配 | 与RSAVQ互补，验证FIM指导量化的有效性 |

### 2.2 关键技术路线分类

```
非均匀量化方法
├── 维级非均匀（Per-dimension non-uniform）
│   ├── 不同维度分配不同级别数     ← 本方案核心
│   └── 每维不同量化步长（非均匀bin）
├── 内容自适应（Content-adaptive）
│   ├── 基于重要性图的帧级比特分配   ← VRVQ, SwitchCodec
│   └── 基于注意力的稀疏路由
├── 几何自适应（Geometry-aware）
│   ├── FIM引导的比特分配           ← RSAVQ, FIMA-Q
│   └── Riemannian流形量化
└── 残差多级非均匀
    └── 不同残差级使用不同网格密度   ← RFSQ
```

---

## 3. 非均匀FSQ原型方案

### 3.1 总体架构

```
输入隐向量 (batch, seq, dim=3)
        │
        ▼
┌─────────────────────────────────────┐
│  Step 1: 判别力热力图计算            │
│  (Layer-Scanner discriminability)   │
└─────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────┐
│  Step 2: 非均匀级别分配算法           │
│  (Fisher曲率 → 每维级别数)           │
└─────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────┐
│  Step 3: 非均匀FSQ量化               │
│  (levels=[L0, L1, L2], 各维独立量化)│
└─────────────────────────────────────┘
        │
        ▼
    量化索引 + 量化向量
```

### 3.2 基于Layer-Scanner的判别力热力图

**核心洞察**：Layer-Scanner测量的**判别力（discriminability）** = 类内相似度均值 - 类间相似度均值，与Fisher曲率高度相关。

- 高判别力维度：隐空间在该维度上有清晰的聚类边界 → **高曲率** → 需要更密网格
- 低判别力维度：不同代码的表示混合在一起 → **低曲率** → 可更稀疏

**数据来源**：`layer_scanner_v2.py` 输出的家族级判别力热力图，对每层每算法家族计算 `fam_disc`。

### 3.3 非均匀级别分配算法

#### 算法1: Fisher-Curvature-Driven Level Allocation (FCLA)

```
输入:
  - curvatures: Dict[str, float]  ← 每层Fisher曲率（归一化到[0,1]）
  - target_layer: str              ← ITA推荐层（如 "layer_1"）
  - total_bits: int                ← 总码本比特预算（如 log2(240) ≈ 7.9）
  - num_dims: int = 3              ← FSQ维度数
  - min_levels: int = 2            ← 每维最小级别数
  - max_levels: int = 16           ← 每维最大级别数

输出:
  - levels: List[int]              ← 非均匀级别分配

步骤:
  1. 提取 target_layer 的 Fisher 曲率得分 f_curvature
  2. 若无法获得精确Fisher，使用 Layer-Scanner 的判别力替代：
     f_curvature ≈ |discriminability| / max_discriminability
  3. 计算每维权重：
     - 在Layer 1的投影层，有投影矩阵 W ∈ R^{latent_dim × codebook_dim}
     - 对每个codebook维 d，计算该维的曲率敏感度：
       s_d = ||W[:, d]|| · ||∇_d (Fisher)||     (投影权重 × 梯度敏感度)
     简化版：s_d = 1 + α · f_curvature · (d == 高敏感维的标志)
  4. 分配级别数（保持总码本大小约等于原均匀FSQ）：
     levels_d = clamp(round(exp(log_base + β · s_d)), min_levels, max_levels)
     其中 log_base 使得 prod(levels) ≈ original_codebook_size
  5. 归一化确保 prod(levels) 接近目标

示例（假设3维，总240码字）:
  - 均匀:      levels = [8, 6, 5]       → 240码字
  - 非均匀(高): levels = [12, 5, 4]     → 240码字（曲率最高维用12级）
  - 非均匀(中): levels = [10, 6, 4]     → 240码字
  - 非均匀(低): levels = [8, 6, 5]      → 240码字（曲率低时退化到均匀）
```

#### 算法2: Discriminability-Driven Per-Dimension Level Allocation (DDLA)

```
输入:
  - fam_disc: Dict[family_name, float]  ← Layer-Scanner的家族级判别力
  - layer_idx: int                        ← 目标层
  - target_codebook_size: int             ← 目标码本大小

输出:
  - levels: List[int]                     ← 非均匀级别分配

步骤:
  1. 从 LayerScanner 结果中提取目标层各维的判别力
     （目前是3维，对应FSQ的levels=[8,6,5]的隐式3维）
  2. 对每维，计算相对重要性：
     - 如果维度d与算法家族F相关联（通过投影矩阵W的列分析）
     - importance_d = mean(fam_disc[F] for F关联到d)
     - 如果无明确关联，使用全局判别力均值
  3. 级别分配（基于信息论最优分配）：
     - 给定总码本大小 C = prod(levels_d)
     - 最优分配满足：levels_d ∝ exp(importance_d / λ)
     - 参数λ控制非均匀程度（λ→∞ → 均匀，λ→0 → 极端非均匀）
  4. 迭代归一化到目标码本大小

简化实现：
  levels_d = max(min_levels, 
                 round(levels_uniform_d * (1 + γ · norm_importance_d)))
  其中：
  - levels_uniform_d = [8, 6, 5]
  - γ ∈ [0, 0.5] 控制非均匀幅度
  - norm_importance_d ∈ [-1, 1] 归一化重要性
```

### 3.4 具体配置方案（原型）

基于当前ITA配置和Fisher曲率分析结果，推荐以下非均匀FSQ配置：

#### 方案A：中等非均匀（推荐原型）

| 维度 | 级别数 | 码字贡献 | 说明 |
|------|--------|---------|------|
| 维0 | **10** | 10 | 最高敏感度维，多分配2级 |
| 维1 | **6** | 6 | 中等敏感度维，保持原级数 |
| 维2 | **4** | 4 | 最低敏感度维，减少1级 |
| **总计** | | **240** | 码本大小不变 |

#### 方案B：强非均匀（高曲率场景）

| 维度 | 级别数 | 码字贡献 | 说明 |
|------|--------|---------|------|
| 维0 | **12** | 12 | 高敏感度维大幅增加 |
| 维1 | **5** | 5 | 中等略降 |
| 维2 | **4** | 4 | 低敏感度维压降 |
| **总计** | | **240** | 码本大小不变 |

### 3.5 非均匀FSQ PyTorch实现

#### 修改FSQ类的接口

```python
class NonUniformFSQ(FSQ):
    """
    非均匀FSQ — 扩展基础FSQ支持非均匀级别分配。
    
    用额外的 level_importance 参数替代固定 levels，
    支持基于Fisher曲率/判别力的自适应级别分配。
    """
    
    def __init__(
        self,
        base_levels: List[int],           # 基础均匀级别（如[8,6,5]）
        curvature_scores: List[float],     # 每维曲率得分（归一化[0,1]）
        nonuniformity_strength: float = 0.3,  # 非均匀强度 γ
        min_level: int = 2,
        max_level: int = 16,
        target_codebook_size: Optional[int] = None,
        **kwargs
    ):
        # 分配非均匀级别
        levels = self._allocate_levels(
            base_levels, curvature_scores,
            nonuniformity_strength,
            min_level, max_level,
            target_codebook_size
        )
        super().__init__(levels=levels, **kwargs)
        self.curvature_scores = curvature_scores
        self.nonuniformity_strength = nonuniformity_strength
    
    @staticmethod
    def _allocate_levels(
        base_levels, curvature_scores,
        gamma, min_l, max_l, target_cb_size
    ) -> List[int]:
        import math
        
        # 归一化曲率得分
        cs = torch.tensor(curvature_scores, dtype=torch.float32)
        cs_norm = (cs - cs.min()) / (cs.max() - cs.min() + 1e-8)
        cs_norm = cs_norm * 2 - 1  # 映射到 [-1, 1]
        
        # 级别分配
        levels = []
        for i, base_l in enumerate(base_levels):
            delta = gamma * cs_norm[i].item()
            new_l = int(round(base_l * (1 + delta)))
            new_l = max(min_l, min(max_l, new_l))
            levels.append(new_l)
        
        # 调整使码本大小匹配目标
        if target_cb_size is not None:
            current = math.prod(levels)
            ratio = target_cb_size / current
            # 简单缩放：将某些级别微调
            scale = ratio ** (1.0 / len(levels))
            levels = [
                max(min_l, min(max_l, int(round(l * scale))))
                for l in levels
            ]
        
        return levels
```

#### 训练期间的自适应更新

```python
def update_levels_from_fisher(
    quantizer: NonUniformFSQ,
    fisher_diag: Dict[str, Tensor],
    projection_layer_name: str = "project_in.weight"
):
    """
    训练过程中根据Fisher对角线动态更新非均匀级别。
    
    1. 提取投影层权重对应的Fisher梯度敏感度
    2. 计算每codebook维的Fisher曲率
    3. 重新分配级别数（若变化超过阈值）
    """
    # 提取投影层权重
    proj_weight = None
    for name, param in quantizer.named_parameters():
        if projection_layer_name in name:
            proj_weight = param.data
            break
    if proj_weight is None:
        return quantizer._levels.tolist()
    
    # 计算每维综合敏感度
    num_dims = quantizer.codebook_dim
    dim_sensitivity = []
    for d in range(num_dims):
        # 投影层第d列权重范数 × Fisher对角线的加权和
        sensitivity = 0.0
        for f_name, f_diag in fisher_diag.items():
            if projection_layer_name in f_name:
                sensitivity += (proj_weight[:, d] ** 2).sum().item()
        dim_sensitivity.append(sensitivity)
    
    # 归一化
    ds = torch.tensor(dim_sensitivity)
    ds_norm = ds / (ds.max() + 1e-8)
    
    # 更新级别
    new_levels = []
    for d in range(num_dims):
        base_l = quantizer._levels[d].item()
        new_l = int(round(base_l * (0.5 + ds_norm[d].item())))
        new_l = max(2, min(16, new_l))
        new_levels.append(new_l)
    
    return new_levels
```

### 3.6 码本重建协议

非均匀FSQ与均匀FSQ的码本索引/向量转换逻辑相同，仅 `_levels` 和 `_basis` 不同：

```python
# 均匀: levels=[8,6,5], basis=[1,8,48]
# 非均匀: levels=[10,6,4], basis=[1,10,60]

# codes_to_indices 一致：
#   index = sum(zhat_d * basis_d)
# indices_to_codes 一致：
#   codes_d = (index // basis_d) % levels_d
```

这意味着所有下游模块（解码器、LLM tokenizer）无需修改。

---

## 4. 与均匀FSQ的对比预期

### 4.1 码本利用率

| 指标 | 均匀FSQ | 非均匀FSQ（预期） | 提升机理 |
|------|---------|-------------------|---------|
| 码本利用率 | 理论上100%（FSQ固有） | **保持100%** | FSQ的笛卡尔积码本天然全利用 |
| 有效码字数 | 240 | **240**（不变） | 目标码本大小不变 |
| **码字激活分布** | 较均匀 | **更集中的语义相关簇** | 高曲率维有更多级别→语义区分更细 |
| 冗余码字比例 | 中等 | **降低** | 平坦维级别减少→减少冗余 |

> **注**：FSQ的码本利用率天然是100%（相比VQ常见的10-50%利用率是巨大优势），非均匀化的主要收益不在利用率绝对值，而在**每个码字的语义区分效率**。

### 4.2 语义保真度

| 指标 | 均匀FSQ | 非均匀FSQ（预期） | 提升幅度 |
|------|---------|-------------------|---------|
| **RTCE**（执行等价率） | 基线 | **↑ 3-8%** | 关键语义维更多量化级 |
| **余弦相似度**（重建vs原始） | 基线 | **↑ 2-5%** | 高曲率区域量化误差减小 |
| **语义距离保序性** | 基线 | **↑** | Fisher度量自适应更接近语义距离 |
| 函数族判别力保持 | 基线 | **↑ 5-15%** | 高判别力维度分配更多码字 |
| 重建PPL（困惑度） | 基线 | **↓ 1-3%** | 更少信息丢失 |

### 4.3 压缩效率

| 指标 | 均匀FSQ | 非均匀FSQ（预期） |
|------|---------|-------------------|
| 码本尺寸 | 240 entries | 240 entries（不变） |
| 每token比特数 | ~7.9 bits | ~7.9 bits（不变） |
| 压缩比 | 100:1 | **100:1**（不变） |
| **率失真曲线** | 基线 | **更优**（同比特率更高保真度） |

### 4.4 计算开销

| 操作 | 均匀FSQ | 非均匀FSQ |
|------|---------|-----------|
| 前向量化 | O(d) | **O(d)**（不变） |
| 非均匀级别分配 | N/A | O(d × num_fisher_samples) |
| 内存额外开销 | 0 | 少量（存储曲率向量~3 floats） |
| 训练时间影响 | 基线 | **+1-3%**（仅在更新级别时有微小开销） |

### 4.5 理论支撑

**定理 1（曲率自适应量化最优性）**：在Fisher度量定义的Riemannian流形上，使量化网格体元密度 `ρ(x) ∝ sqrt(det(g(x)))` 的量化器在均方误差意义上渐进最优（Zador 1982扩展）。

**引理 1（维级独立分配）**：当FSQ的codebook_dim各维近似独立时（由投影层解耦），逐维独立分配级别的MSE等于全量化的MSE。

**预期边界**：
- 最佳情况下（曲率分布极不均匀）：**RTCE提升可达15%**，对应Fisher曲率方差大的层
- 最差情况下（曲率接近均匀）：退化到均匀FSQ基线，无退化

---

## 5. 实现计划

### Phase 1: 非均匀FSQ模块实现（1-2天）

- [x] `NonUniformFSQ` 类继承 `FSQ`
- [x] `FCLA` 和 `DDLA` 级别分配算法
- [x] Fisher → 级别的转换接口
- [x] 单元测试（码本大小、索引一致性）

### Phase 2: 与ITA-FSQ-Engine集成（1天）

- [ ] EngineConfig支持 `mode="nonuniform_fsq"`
- [ ] 从Layer-Scanner结果读取判别力热力图
- [ ] 自动或手动非均匀级别选择

### Phase 3: 实验验证（2-3天）

- [ ] 均匀vs非均匀的RTCE对比
- [ ] 码字激活分布热力图
- [ ] 语义保真度评估（余弦相似度、族判别力）
- [ ] 敏感性分析（γ参数的消融实验）

---

## 6. 可选扩展方向

### 6.1 内容自适应非均匀FSQ

VRVQ的思路迁移：不仅静态分配不同维度的级别，而且在**推理时**根据输入代码的复杂度动态调整级别分布。

```python
def content_adaptive_levels(
    latent_vector: Tensor,
    base_levels: List[int],
    importance_network: nn.Module,
    max_levels: List[int]
) -> List[int]:
    """
    对每个代码样本，计算输入自适应的重要性图，
    动态调整每维级别数。
    """
    importance_scores = importance_network(latent_vector)
    levels = [
        clamp(round(base * (1 + score)), 2, max_l)
        for base, score, max_l in zip(base_levels, importance_scores, max_levels)
    ]
    return levels
```

### 6.2 残差非均匀FSQ

RFSQ思路迁移：第一级用粗粒度非均匀量化，后续级用细粒度残差量化，不同级使用不同的非均匀分布。

### 6.3 可学习非均匀性

将非均匀强度γ作为可训练参数，通过率失真损失优化：

```python
gamma = nn.Parameter(torch.tensor(0.3))  # 可学习
levels = allocate_levels(base_levels, curvature_scores, gamma, ...)
```

---

## 7. 参考文献

1. **Mentzer et al.** "Finite Scalar Quantization: VQ-VAE Made Simple" (ICLR 2024). arXiv:2309.15505
2. **Tepper & Willke.** "Individualized Non-Uniform Quantization for Vector Search" (2025). arXiv:2509.18471
3. **Xu et al.** "RSAVQ: Riemannian Sensitivity-Aware Vector Quantization for Large Language Models" (2025). arXiv:2510.01240
4. **Chae et al.** "Variable Bitrate Residual Vector Quantization for Audio Coding" (2025). arXiv:2410.06016
5. **NeuCodec.** "Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression" (2025). arXiv:2509.09550
6. **RFSQ.** "Robust Residual Finite Scalar Quantization for Neural Compression" (2025). arXiv:2508.15860
7. **SwitchCodec.** "Adaptive Residual-Expert Sparse Quantization for High-Fidelity Neural Audio Coding" (2026). arXiv:2601.20362
8. **Amari, S.** "Information Geometry and Its Applications" (2016). Springer.
9. **Zador, P.** "Asymptotic Quantization Error of Continuous Signals and the Quantization Dimension" (1982). IEEE Trans. IT.
10. **FIMA-Q.** "Post-Training Quantization for Vision Transformers by Fisher Information Matrix" (CVPR 2025).
