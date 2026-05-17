"""
ITA — Intelligence-Transformation-Architecture / 智转架构
=========================================================

代码语义编码与可逆压缩系统。

核心命题：代码是否存在一种比 token 更接近"语义本体"的中间表示，
且这个表示可以被压缩、检验、恢复？

架构：
    ┌─────────────────────────────────────────┐
    │          ITA Pipeline                     │
    │                                          │
    │   Code ──→ Encoder ──→ Latent ──→ Decoder ──→ Recovered Code │
    │              │                            │                    │
    │              └── FSQ Quantizer ───────────┘                    │
    │                                          │
    │   Round-Trip: encode→decode→re-encode    │
    │   Evaluation: execution equivalence      │
    └─────────────────────────────────────────┘

技术路线 (M1):
    1. 冻结 Qwen-Coder-1.5B / DeepSeek-Coder-1.5B
    2. 提取隐状态 (last hidden state)
    3. 极小投影层 → FSQ 量化器
    4. 解码恢复 (投影层逆映射 + Generation Head)

版本: v1.0.0 | 启动: 2026-05-18
"""

__version__ = "1.0.0"
__project__ = "ITA — Intelligence-Transformation-Architecture"
