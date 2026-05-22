# ITA项目工具与方法论评估报告

> 搜集时间：2026年5月 | 评估目标：为ITA项目（当前栈：Qwen-Coder-1.5B + FSQ + HumanEval）寻找最新替代/增强方案

---

## 目录
1. [最新神经压缩方法（2024-2026）](#1-最新神经压缩方法2024-2026)
2. [代码表示的SOTA模型和Embedding](#2-代码表示的sota模型和embedding)
3. [离散表示学习的最新进展（FSQ之后）](#3-离散表示学习的最新进展fsq之后)
4. [Steering/可解释性的新工具](#4-steering可解释性的新工具)
5. [代码等价性验证的最新工具](#5-代码等价性验证的最新工具)
6. [可从GitHub直接获取的高质量代码数据集](#6-可从github直接获取的高质量代码数据集)

---

## 1. 最新神经压缩方法（2024-2026）

### 1.1 QTIP — Quantization with Trellises and Incoherence Processing

| 维度 | 详情 |
|---|---|
| **工具/方法名** | QTIP |
| **发布时间** | 2024年6月（NeurIPS 2024） |
| **开源状态** | ✅ 完全开源，MIT License |
| **核心思想** | 使用Trellis编码量化（TCQ）替代传统标量量化，结合非相干性处理实现超高维量化。支持2-4 bit/weight压缩。 |
| **与ITA的适用性** | ★★★★★ 极高。ITA需要高效的神经压缩方案，QTIP的Trellis编码思想可直接用于压缩代码模型中间激活或权重。其非相干性处理技术可与FSQ结合，实现更高质量的离散表示。 |
| **获取方式** | GitHub: `github.com/Cornell-RelaxML/qtip` |

### 1.2 AQLM + PV-Tuning — Additive Quantization for LLMs

| 维度 | 详情 |
|---|---|
| **工具/方法名** | AQLM + PV-Tuning |
| **发布时间** | 2024年1月（ICLR 2024），PV-Tuning 2024年11月（NeurIPS 2024 Oral） |
| **开源状态** | ✅ 完全开源，HuggingFace上有预量化模型 |
| **核心思想** | 将信息检索中的加性量化（Additive Quantization）引入LLM权重量化，结合PV-Tuning突破STE估计限制，在2 bit/weight上达到SOTA。 |
| **与ITA的适用性** | ★★★★★ 极高。AQLM是目前2-bit压缩的最优方案，可直接替换ITA中的FSQ用于模型权重的极端压缩。PV-Tuning的调优方法可用于微调压缩后的表示质量。 |
| **获取方式** | GitHub: `github.com/Vahe1994/AQLM`；HuggingFace: `ISTA-DASLab` 组织下的预量化模型 |

### 1.3 SliM-LLM — Salience-Driven Mixed-Precision Quantization

| 维度 | 详情 |
|---|---|
| **工具/方法名** | SliM-LLM |
| **发布时间** | 2024年5月（ICML 2025） |
| **开源状态** | ✅ 完全开源 |
| **核心思想** | 基于权重显著性驱动的混合精度量化框架，在group-wise级别分配不同比特宽度，2-bit混合精度下保持高精度。 |
| **与ITA的适用性** | ★★★★☆ 高。混合精度思想适合ITA中不同重要性组件的差异化压缩。但其主要面向权重而非激活/隐状态，与FSQ的离散表示场景有差异。 |
| **获取方式** | GitHub: `github.com/Aaronhuang-778/SliM-LLM` |

### 1.4 QuIP# — Even Better LLM Quantization

| 维度 | 详情 |
|---|---|
| **工具/方法名** | QuIP# |
| **发布时间** | 2024年2月 |
| **开源状态** | ✅ 开源 |
| **核心思想** | 改进版QuIP，使用Hadamard非相干性处理+优化的Lattice量化，在≤4 bit极端压缩下达到SOTA。 |
| **与ITA的适用性** | ★★★★☆ 高。QuIP#的非相干性处理思想可与ITA中的FSQ整合。但QTIP在TCQ路径上更进一步，优先推荐QTIP。 |
| **获取方式** | GitHub: `github.com/Cornell-RelaxML/quip` |

### 1.5 推荐排序

| 优先级 | 方法 | 理由 |
|---|---|---|
| 🥇 | QTIP | TCQ + 非相干性处理，2024年最创新的量化范式 |
| 🥇 | AQLM + PV-Tuning | 2-bit SOTA，代码质量高，已广泛集成 |
| 🥈 | SliM-LLM | 混合精度方向适合差异化压缩 |
| 🥉 | QuIP# | 经典方法改进，知识可借鉴 |

---

## 2. 代码表示的SOTA模型和Embedding

### 2.1 CodeXEmbed (SFR-Embedding-Code)

| 维度 | 详情 |
|---|---|
| **工具/方法名** | CodeXEmbed / SFR-Embedding-Code |
| **发布时间** | 2025年1月 |
| **开源状态** | ✅ 开源（400M/2B/7B三个尺寸） |
| **核心能力** | Salesforce AI Research出品，在CoIR基准上排名第1，支持12种编程语言的代码检索，训练pipeline融合5种代码检索任务。400M到7B参数范围可选。 |
| **与ITA的适用性** | ★★★★★ 极高。这是目前最强的代码embedding模型，远超CodeBERT。400M版本适合ITA的轻量需求，可直接替换CodeBERT作为代码表示backbone。CoIR排名第1证明了其在代码检索上的统治力。 |
| **获取方式** | HuggingFace: `Salesforce/SFR-Embedding-Code-2B_R` 等 |
| **论文** | `arxiv.org/abs/2411.12644` |

### 2.2 ModernBERT

| 维度 | 详情 |
|---|---|
| **工具/方法名** | ModernBERT |
| **发布时间** | 2024年12月 |
| **开源状态** | ✅ 完全开源，Apache 2.0 License |
| **核心能力** | Answer.AI和LightOn联合发布，是BERT的现代化替代品。训练于2万亿token（含代码数据），原生支持8192序列长度，编码器-Only架构。Base版本约150M参数，比CodeBERT更高效。 |
| **与ITA的适用性** | ★★★★★ 极高。ModernBERT是ITA当前CodeBERT替换的最直接选项：(1) 编码器架构兼容；(2) 训练数据包含代码，天然适合代码理解；(3) 8192长度远超BERT的512；(4) 参数适中。可直接作为代码特征提取器。 |
| **获取方式** | GitHub: `github.com/AnswerDotAI/ModernBERT`；HuggingFace: `answerdotai/ModernBERT-base` |
| **论文** | `arxiv.org/abs/2412.13663` |

### 2.3 StarCoder2

| 维度 | 详情 |
|---|---|
| **工具/方法名** | StarCoder2（3B/7B/15B） |
| **发布时间** | 2024年3月 |
| **开源状态** | ✅ 完全开源 |
| **核心能力** | BigCode项目的最新代码LLM，训练于The Stack v2（600+编程语言）。3B/7B/15B三种尺寸。支持代码生成、补全、嵌入等任务。 |
| **与ITA的适用性** | ★★★★☆ 高。3B版本可作为ITA的代码生成模型替代品（替换Qwen-Coder-1.5B）。但其decoder-only架构不适合直接做code embedding，需用最后一个隐状态作为表示。更适合作为生成器而非编码器。 |
| **获取方式** | GitHub: `github.com/bigcode-project/starcoder2`；HuggingFace: `bigcode/starcoder2-3b` 等 |

### 2.4 CodeT5+

| 维度 | 详情 |
|---|---|
| **工具/方法名** | CodeT5+ |
| **发布时间** | 2024年 |
| **开源状态** | ✅ 开源 |
| **核心能力** | 编码器-解码器架构，支持代码理解与生成双任务。220M/770M参数版本。 |
| **与ITA的适用性** | ★★★☆☆ 中等。编码器部分可用于embedding，但与ModernBERT和CodeXEmbed相比已非最新。如果ITA需要编码器-解码器架构的特定能力可考虑。 |
| **获取方式** | GitHub: `github.com/salesforce/CodeT5` |

### 2.5 推荐排序

| 优先级 | 模型 | 推荐用途 |
|---|---|---|
| 🥇 | **ModernBERT-base** | **替换CodeBERT作为代码编码器（首推）** |
| 🥇 | **CodeXEmbed-400M** | **替换CodeBERT作为代码检索embedding（CoIR第1）** |
| 🥈 | StarCoder2-3B | 替换Qwen-Coder-1.5B作为代码生成器 |
| 🥉 | CodeT5+ | 需要编码器-解码器架构时备选 |

---

## 3. 离散表示学习的最新进展（FSQ之后）

### 3.1 RFSQ — Robust Residual Finite Scalar Quantization

| 维度 | 详情 |
|---|---|
| **工具/方法名** | RFSQ（Robust Residual Finite Scalar Quantization） |
| **发布时间** | 2025年8月 |
| **开源状态** | 论文已发表，代码待查 |
| **核心思想** | 针对FSQ的多阶段残差量化中的"残差幅度衰减"问题，提出鲁棒残差FSQ。结合LayerNorm获得9.7% L1改进和17.4%感知损失改进。在ImageNet上显著超越VQ-EMA、FSQ、LFQ等基线。 |
| **与ITA的适用性** | ★★★★★ 极高。这是FSQ最直接的改进版本，解决了ITA中FSQ量化多步残差时信号衰减的问题。直接替换ITA中FSQ量化器即可获得更好质量。 |
| **获取方式** | 论文: `arxiv.org/abs/2508.15860` |

### 3.2 iFSQ — Improving FSQ with 1 Line of Code

| 维度 | 详情 |
|---|---|
| **工具/方法名** | iFSQ |
| **发布时间** | 2026年1月 |
| **开源状态** | ✅ 开源（1行代码修改） |
| **核心思想** | 提出分布感知的FSQ改进：将高斯分布的latent转换为均匀先验（仅需1行代码），大幅提升图像生成质量。 |
| **与ITA的适用性** | ★★★★☆ 高。极低的实现成本（1行代码），几乎无风险地改善FSQ表示质量。可直接整合到ITA pipeline中。 |
| **获取方式** | 论文: `arxiv.org/abs/2601.17124` |

### 3.3 LFQ — Lookup-Free Quantization

| 维度 | 详情 |
|---|---|
| **工具/方法名** | LFQ（Lookup-Free Quantization） |
| **发布时间** | 2023年10月（MAGVIT-v2），2024年广泛采用 |
| **开源状态** | ✅ 开源（在vector-quantize-pytorch中实现） |
| **核心思想** | 完全消除codebook和embedding lookup，每个维度直接量化为{+1, -1}。使vocabulary size达到2^d。比FSQ更简单、更高效。 |
| **与ITA的适用性** | ★★★★☆ 高。LFQ的极简设计非常适合ITA的轻量需求。没有codebook意味着没有死code问题。可与FSQ互为替代方案/实验对比基线。 |
| **获取方式** | GitHub: `github.com/lucidrains/vector-quantize-pytorch`（已集成） |
| **论文** | `arxiv.org/abs/2310.05737`（Language Model Beats Diffusion — Tokenizer is Key） |

### 3.4 SimVQ — Addressing Representation Collapse in VQ

| 维度 | 详情 |
|---|---|
| **工具/方法名** | SimVQ |
| **发布时间** | 2024年 |
| **开源状态** | ✅ 有官方实现 |
| **核心思想** | 用一个线性层替代VQ中的codebook查找，解决表示坍塌问题。保持离散表示的同时消除死code。 |
| **与ITA的适用性** | ★★★★☆ 高。ITA当前使用FSQ已避免codebook坍塌，但SimVQ的线性替代方案为离散表示提供了另一个设计维度，可结合使用。 |
| **获取方式** | 通过离散tokenization综述链接 `github.com/jindongli-Ai/LLM-Discrete-Tokenization-Survey` 追踪 |

### 3.5 推荐排序

| 优先级 | 方法 | 理由 |
|---|---|---|
| 🥇 | **RFSQ** | FSQ最直接的进化版，解决残差衰减问题 |
| 🥇 | **iFSQ** | 1行代码改良，零成本尝试 |
| 🥈 | **LFQ** | 完全无codebook，极简替代方案 |
| 🥉 | SimVQ | 线性替代方案的理论价值 |

---

## 4. Steering/可解释性的新工具

### 4.1 CAST — Conditional Activation Steering (IBM Steer Library)

| 维度 | 详情 |
|---|---|
| **工具/方法名** | CAST（Conditional Activation Steering）+ IBM activation-steering库 |
| **发布时间** | 2024年9月（ICLR 2025 Spotlight） |
| **开源状态** | ✅ 完全开源，Apache 2.0 License |
| **核心能力** | 支持条件式激活操控：根据输入上下文选择性应用steering向量。可编程规则如"如果输入包含有害内容则拒绝回答"。比CAA更灵活——不仅无条件偏置，而能做条件判断。IBM开源库同时提供向量提取和应用工具。 |
| **与ITA的适用性** | ★★★★★ 极高。ITA当前使用CAA方法，CAST是其直接进化：更精确的条件控制、更细粒度的behavior调控。IBM的库可直接集成，支持多种LLM。适合ITA中的代码生成行为操控（如控制输出风格、安全属性等）。 |
| **获取方式** | GitHub: `github.com/IBM/activation-steering` |
| **论文** | `arxiv.org/abs/2409.05907` |

### 4.2 Dialz — Python Toolkit for Steering Vectors

| 维度 | 详情 |
|---|---|
| **工具/方法名** | Dialz |
| **发布时间** | 2025年5月（ACL 2025 Demo） |
| **开源状态** | ✅ 完全开源，PyPI可安装 |
| **核心能力** | 专门为steering vectors设计的Python工具包。支持：创建对比对数据集、计算和应用steering vectors、可视化分析。设计简洁，API友好。 |
| **与ITA的适用性** | ★★★★★ 极高。Dialz是最新一代steering工具，比CAA更系统化。其对比对数据集生成能力对ITA的高质量代码生成调控非常有价值。pip install dialz即可使用，集成成本极低。 |
| **获取方式** | GitHub: `github.com/cardiffnlp/dialz`；`pip install dialz` |
| **论文** | `arxiv.org/abs/2505.06262` |

### 4.3 FGAA — Feature Guided Activation Additions

| 维度 | 详情 |
|---|---|
| **工具/方法名** | FGAA（Feature Guided Activation Additions） |
| **发布时间** | 2025年1月 |
| **开源状态** | ✅ 开源 |
| **核心思想** | 结合稀疏自编码器（SAE）的特征解释和CAA的steering能力，利用SAE学到的可解释特征来引导激活添加，使steering更具可解释性和精度。 |
| **与ITA的适用性** | ★★★★☆ 高。FGAA提供了比CAA更可解释的steering——可以在特征级别理解ITA模型的内部表示。但依赖SAE训练，实现成本高于纯CAA/CAST。 |
| **获取方式** | 论文: `arxiv.org/abs/2501.09929` |

### 4.4 Self-Steering (COLM 2025)

| 维度 | 详情 |
|---|---|
| **工具/方法名** | Self-Steering |
| **发布时间** | 2025年（COLM 2025） |
| **开源状态** | ✅ 开源 |
| **核心思想** | 让模型自己生成steering示例，无需人工标注对比对。自我引导方法，自动化程度高。 |
| **与ITA的适用性** | ★★★★☆ 高。ITA项目可能缺乏大量人工标注的steering对比对，Self-Steering的自生成能力可解决这一瓶颈。 |
| **获取方式** | GitHub: `github.com/gabegrand/self-steering` |

### 4.5 EasyEdit2 — Steering Framework

| 维度 | 详情 |
|---|---|
| **工具/方法名** | EasyEdit2 |
| **发布时间** | 2025年（EMNLP 2025 Demo） |
| **开源状态** | ✅ 开源 |
| **核心能力** | 用于编辑和控制LLM行为的plug-and-play框架，支持知识的精准修改。 |
| **与ITA的适用性** | ★★★☆☆ 中等。更多面向知识编辑而非行为steering，但可做备选。 |
| **获取方式** | 论文: `aclanthology.org/2025.emnlp-demos.38` |

### 4.6 推荐排序

| 优先级 | 工具 | 理由 |
|---|---|---|
| 🥇 | **CAST + IBM activation-steering库** | CAA的直接进化版，条件控制能力革命性提升 |
| 🥇 | **Dialz** | 最系统的Python steering工具包，pip即用 |
| 🥈 | **Self-Steering** | 无需人工标注，自动化steering |
| 🥉 | FGAA | 可解释性更强的steering，适合需要理解模型内部时 |

---

## 5. 代码等价性验证的最新工具

### 5.1 VerifOx — Path-wise Symbolic Execution for C Equivalence

| 维度 | 详情 |
|---|---|
| **工具/方法名** | VerifOx |
| **发布时间** | 2024年（CProver项目持续更新） |
| **开源状态** | ✅ 开源（学术使用） |
| **核心能力** | 基于路径的符号执行工具，专门用于C程序等价性检查。支持C89/C99标准，自动比较两个函数是否语义等价。 |
| **与ITA的适用性** | ★★★☆☆ 中等。ITA主要面向Python代码，VerifOx仅支持C。但符号执行方法论值得借鉴。如果ITA涉及C代码的等价性验证场景（如编译验证、代码变换验证），则非常有用。 |
| **获取方式** | `cprover.org/verifox` |

### 5.2 TrainVerify — Equivalence-Based Verification for LLM Training

| 维度 | 详情 |
|---|---|
| **工具/方法名** | TrainVerify |
| **发布时间** | 2025年（SOSP 2025） |
| **开源状态** | ✅ 开源（Python实现，~6000行代码，使用Z3求解器） |
| **核心能力** | 用于分布式LLM训练的等价性验证框架。通过代数表达式和Z3求解器验证训练中数据并行组的行为一致性。6000行Python代码实现。 |
| **与ITA的适用性** | ★★★★☆ 高。TrainVerify的Z3+代数表达式验证方法可直接用于ITA的代码等价性判断。其Python实现和Z3使用方式与ITA技术栈兼容。代码量和架构适合借鉴和适配。 |
| **获取方式** | 论文: `orderlab.io/paper/trainverify-sosp25.pdf` |

### 5.3 AISE — Symbolic Verifier (Abstract Interpretation + Symbolic Execution)

| 维度 | 详情 |
|---|---|
| **工具/方法名** | AISE |
| **发布时间** | 2024年 |
| **开源状态** | ✅ 开源 |
| **核心能力** | 结合抽象解释和符号执行的C程序验证器，支持安全属性的自动化验证。 |
| **与ITA的适用性** | ★★★☆☆ 中等。同样面向C语言。方法论上，抽象解释+符号执行的结合思路可用于设计ITA中Python代码的语义分析。 |
| **获取方式** | 通过香橙派formal methods工具站: `fm-tools.sosy-lab.org` |

### 5.4 LL-based Agentic Code Reasoning + LLMLift

| 维度 | 详情 |
|---|---|
| **工具/方法名** | Agentic Code Reasoning / LLMLift |
| **发布时间** | 2024-2025年 |
| **开源状态** | 部分开源 |
| **核心能力** | (1) Agentic Code Reasoning (arXiv 2025): 使用LLM agent进行代码等价性推理，在patch等价验证上达到93%准确率（Opus-4.5）。 (2) LLMLift (NeurIPS 2024): 使用LLM辅助验证代码变换（transpilation）的正确性，自动生成验证约束。 |
| **与ITA的适用性** | ★★★★★ 极高。这是最直接适用于ITA的验证方案——用LLM agent做代码等价性判断，无需传统符号执行的C语言限制。直接在Python环境下工作。准确率93%意味着已接近实用水平，可与ITA的代码生成pipeline集成。 |
| **获取方式** | 论文: `arxiv.org/abs/2603.01896`（Agentic Code Reasoning）；NeurIPS 2024（LLMLift） |

### 5.5 推荐排序

| 优先级 | 工具 | 理由 |
|---|---|---|
| 🥇 | **Agentic Code Reasoning / LLMLift** | LLM基验证，直接适用于Python代码等价判断 |
| 🥇 | **TrainVerify (Z3方法)** | Python + Z3方案，可借鉴代数表达验证思路 |
| 🥈 | VerifOx | 传统符号执行方案，用于C代码等价性验证 |
| 🥉 | AISE | 抽象解释+符号执行的方法论参考 |

---

## 6. 可从GitHub直接获取的高质量代码数据集

### 6.1 The Stack v2

| 维度 | 详情 |
|---|---|
| **数据集名** | The Stack v2 |
| **发布时间** | 2024年3月 |
| **开源状态** | ✅ 完全开放，Permissive License Only过滤版本可用 |
| **规模** | 超过30亿文件，600+编程和标记语言，67TB+（含所有许可），≈900GB（仅permissive） |
| **内容** | BigCode项目出品，StarCoder2的训练数据。包含GitHub上公开仓库的源代码文件，经许可过滤、去重、质量筛选。 |
| **与ITA的适用性** | ★★★★★ 极高。这是目前最大规模的开源代码预训练数据集。ITA可通过Google BigQuery（文件清单）筛选出Python子集进行本地爬取和训练。Python文件在The Stack v2中约有数百万个。 |
| **获取方式** | GitHub: `github.com/bigcode-project/the-stack-v2`；数据通过Google BigQuery公共数据集访问，文件内容通过HuggingFace Datasets或S3下载 |

### 6.2 The Heap — Contamination-Free Code Dataset

| 维度 | 详情 |
|---|---|
| **数据集名** | The Heap |
| **发布时间** | 2025年1月 |
| **开源状态** | ✅ 完全开放 |
| **规模** | 57种编程语言，与主流基准去重（无污染） |
| **内容** | 专门为评估LLM代码能力设计的无污染数据集。所有文件都经过与HumanEval、MBPP、LiveCodeBench等主流基准的去重检查。 |
| **与ITA的适用性** | ★★★★☆ 高。作为评估集价值极高——ITA使用HumanEval作为基准时，The Heap可提供无污染的训练数据，避免数据泄漏。但其规模不如The Stack v2。 |
| **获取方式** | GitHub: 通过论文 `arxiv.org/abs/2501.09653` 追踪仓库链接 |

### 6.3 FineWeb / FineWeb-Edu（含代码子集）

| 维度 | 详情 |
|---|---|
| **数据集名** | FineWeb / FineWeb-Edu |
| **发布时间** | 2024年6月（FineWeb），持续更新 |
| **开源状态** | ✅ 完全开放，HuggingFace上直接可用 |
| **规模** | 15万亿token（FineWeb），其中FineWeb-Edu为高质量教育子集（约1.3万亿token） |
| **内容** | HuggingFace从Common Crawl中提取的高质量web文本。FineWeb-Edu使用Llama3-70B分类器筛选教育质量内容。虽非纯代码数据集，但包含大量技术文档、教程和代码相关网页。 |
| **与ITA的适用性** | ★★★☆☆ 中等。FineWeb不是纯代码数据集，但其高质量文本可作为ITA的辅助训练数据或数据增强来源。FineWeb-Edu中的技术内容有助于模型理解代码上下文。 |
| **获取方式** | HuggingFace: `HuggingFaceFW/fineweb`和`HuggingFaceFW/fineweb-edu`；GitHub: `github.com/huggingface/fineweb-2` |

### 6.4 DCLM-Baseline (DataComp-LM)

| 维度 | 详情 |
|---|---|
| **数据集名** | DCLM-Baseline |
| **发布时间** | 2024年（ICML 2024） |
| **开源状态** | ✅ 完全开放 |
| **规模** | 多版本，高质量过滤版约20GB-几百GB |
| **内容** | 基于模型过滤的精选web文本数据集。使用fastText分类器进行质量筛选，在多项基准上表现优于FineWeb-Edu。 |
| **与ITA的适用性** | ★★★☆☆ 中等。同FineWeb类似，非纯代码数据集，但DCLM的高质量过滤方法论可在ITA中用于筛选GitHub爬取的代码质量。 |
| **获取方式** | HuggingFace: `allenai/dclm-baseline` |

### 6.5 BigDocs

| 维度 | 详情 |
|---|---|
| **数据集名** | BigDocs |
| **发布时间** | 2024年12月（ACL 2025 Findings） |
| **开源状态** | ✅ 完全开放，Permissive License |
| **内容** | 专门为多模态文档和代码任务设计的开放许可数据集。包含代码和文档的配对数据，适合训练代码理解和文档生成的联合模型。 |
| **与ITA的适用性** | ★★★★☆ 高。代码+文档的配对数据对ITA的代码理解任务非常有用。数据经过许可审查，可直接用于训练。 |
| **获取方式** | 通过 `github.com/codefuse-ai/awesome-code-llm` 追踪论文和下载链接 |

### 6.6 LiveCodeBench（基准/评估集）

| 维度 | 详情 |
|---|---|
| **数据集名** | LiveCodeBench |
| **发布时间** | 2024年3月，持续更新 |
| **开源状态** | ✅ 完全开源 |
| **规模** | 持续增长的竞赛题目库（目前454+题） |
| **内容** | 从Codeforces、AtCoder、LeetCode等竞赛平台持续收集新题目，确保无数据污染。比HumanEval更全面的代码能力评估。 |
| **与ITA的适用性** | ★★★★★ 极高。LiveCodeBench是HumanEval的直接升级替代。题目来源多样、持续更新、无污染。ITA应**立即切换**评估基准从HumanEval到LiveCodeBench。 |
| **获取方式** | GitHub: `github.com/livecodebench/livecodebench`；Leaderboard: `livecodebench.github.io` |

### 6.7 推荐排序

| 优先级 | 数据集 | 用途 |
|---|---|---|
| 🥇 | **The Stack v2** | **主要训练数据源（首推）** |
| 🥇 | **LiveCodeBench** | **替换HumanEval作为评估基准** |
| 🥈 | **The Heap** | 无污染评估集 |
| 🥈 | **BigDocs** | 代码+文档配对训练 |
| 🥉 | FineWeb-Edu | 辅助/增强数据 |

---

## 总结与行动建议

### 最高优先级（立即整合）

| 维度 | 推荐方案 | 行动 |
|---|---|---|
| 评估基准 | **LiveCodeBench** → 替换HumanEval | 下载livecodebench仓库，集成评估pipeline |
| 代码编码器 | **ModernBERT-base** → 替换CodeBERT | 替换CodeBERT为ModernBERT，测试代码理解能力提升 |
| Code Embedding | **CodeXEmbed-400M** → 替换CodeBERT检索 | 作为代码检索和embedding的backbone |
| 离散量化 | **iFSQ（1行代码修改）** → 增强FSQ | 在现有FSQ基础上做分布感知转换 |
| Steering | **Dialz** → 替换/增强CAA | pip install dialz，系统化steering pipeline |

### 第二优先级（实验性整合）

| 维度 | 推荐方案 | 行动 |
|---|---|---|
| 神经压缩 | **RFSQ** → FSQ进化版 | 实现残差FSQ，解决多步量化衰减 |
| Steering | **CAST** → 条件控制 | 集成IBM activation-steering库，实现条件式steering |
| 验证 | **Agentic Code Reasoning** → LLM基等价验证 | 用LLM agent做代码语义等价判断 |
| 训练数据 | **The Stack v2 Python子集** | 通过BigQuery获取Python文件列表，爬取并过滤 |

### 第三优先级（关注/储备）

| 维度 | 推荐方案 |
|---|---|
| 量化 | QTIP（Trellis思想可借鉴到离散表示） |
| Steering | Self-Steering（无需人工标注）、FGAA（可解释steering） |
| 验证 | TrainVerify的Z3方案（代数等价验证） |
| 数据 | The Heap（无污染评估）、BigDocs（文档+代码配对） |

---

*报告生成时间：2026年5月19日*
*数据来源：arXiv、GitHub、ACL/ICLR/NeurIPS/ICML会议、HuggingFace Datasets、Google Scholar*
