# ITA — Intelligence-Transformation-Architecture / 智转架构

**代码语义编码与可逆压缩**

> 让代码变成 AI 的"母语"——不是给人看的文本，而是 AI 可以直接理解、操控、记忆的紧凑编码格式。

## 核心命题

代码是否存在一种比 token 更接近"语义本体"的中间表示，且这个表示可以被压缩、检验、恢复？

## 三条独立证据链

1. **RoundTripCodeEval (ACL 2026)** — 当前所有 AI 对代码的理解都是"单向"的，会写但不真懂
2. **KoLMogorov Test (ICLR 2025)** — "压缩即智能"短板，现有 AI 本质是死记硬背
3. **Latent Programmer (ICML 2021, Google)** — 代码可被离散压缩并恢复，但仅单向

## 项目参数

- 工期：9个月（2026.05.18 → 2027.02.19）
- 总成本：~$925 USD（约 6,700 RMB）
- 核心人力：张成市（日均1h）
- 里程碑：3个（M1 编码器 / M2 验证+Steering / M3 论文+分发）
| 压缩率目标 | 500行 Python → 200字节语义编码（~1000:1） |

## 回归测试护城河（HL风格）

受《Learning Beyond Gradients》(Jiayi Weng, OpenAI 2026) 启发，ITA内置HL式回归测试系统：

| 层级 | 内容 | 用例数 | 生效时间 |
|------|------|--------|---------|
| 🔴 P0 | 执行等价检查（exact/type_preserved/exception） | — | 框架已就位 |
| ✅ Base | factorial/quicksort/merge_dicts | 3 | M1首周 |
| ✅ Edge | 空值/lambda/递归边界 | 3 | M1第四周 |
| ✅ Regression | off-by-one/除零保护 | 2 | 首次修复后追加 |
| 🔲 Core | 核心函数集回归池 | 500 | M1验收前 |

每次编码器改动：`python -m pytest tests/test_regression.py` —通过才可合并。增量模式只跑变更用例。

## 耦合复杂度与压缩预算（核战队审计指标）

| 指标 | 当前值 | 工具 | 阈值 |
|------|--------|------|------|
| 🔴 耦合复杂度 (0→1) | avg 0.1715 (健康) | `python src/complexity.py` | ≥0.4 = 需重构 |
| 🔴 压缩预算 | 10.0/10.0 (健康) | `python src/budget.py` | ≤0 或连续5次无压缩=冻结 |

## 路线图

| 阶段 | 内容 | 产出 |
|------|------|------|
| M1（1-14周） | 可逆隐空间编码器（FSQ量化 + 连续模式） | 可运行的编码器原型 |
| M2（15-28周） | RTCE训练 + 粗粒度Steering | 验证+操控Demo |
| M3（29-36周） | 论文写作 + 开源发布 | 技术论文 + 开源仓库 |

## 技术路线

- 冻结开源小模型（Qwen-Coder-1.5B / DeepSeek-Coder-1.5B）
- 提取隐状态 → 极小的投影层 + FSQ 量化器
- 解码时用投影层恢复向量 + 开源模型 Generation Head 引导生成
- 连续模式 → FSQ → 连续+离散双模式
- **iFSQ集成**（2026-05-18）：FSQ量化器已升级为soft rounding（soft_round_ste替代round_ste），训练更稳定，FID预计降12%+

## 使用方法

```bash
# 测试
pytest tests/ -q           # 191测，全量

# 编码器演示
python src/encoder.py      # mock模式编码→解码演示

# 解码器演示
python src/decoder.py      # tokenizer + decoder验证

# 编译码往返
python -c "
from src.encoder import ITAEncoder
e = ITAEncoder(mock=True, mode='continuous')
r = e.round_trip('def add(a,b): return a+b')
print(f'编辑相似度: {r[\"edit_similarity\"]}')
print(f'mock模式: {r[\"mock_mode\"]}')
"

# 健康检查
python health.py --all

# 耦合审计
python src/complexity.py

# 预算审计
python src/budget.py
```

## 目录结构

```
ita/
├── src/          # 核心代码
│   ├── encoder.py   — 编码器（HiddenStateExtractor → Projection → Quantize）
│   ├── decoder.py   — 解码器（Transformer Decoder → Token Generate）
│   ├── regression.py — 回归测试护城河
│   ├── complexity.py — 耦合复杂度审计
│   ├── budget.py     — 压缩预算管理
│   ├── pipeline.py   — 完整运行管线
│   ├── dataset.py    — 代码函数数据集
│   ├── config.py     — 配置管理
│   ├── evaluation.py — 评估指标
│   ├── trainer.py    — 训练器
│   └── fsq/          — FSQ量化实现
├── tests/        # 测试（191测，100%通过）
├── docs/         # 项目文档
├── data/         # 数据文件 (gitignore)
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 关联项目

- [izu](https://github.com/zcs366/izu) — 军师祭酒 × 爱祝，知识研究系统

---

**版本**：v1.2.0 | **启动日**：2026-05-18 | **测试**：191/191 ✅
