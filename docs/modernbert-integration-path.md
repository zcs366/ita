# ModernBERT 集成路径 v1.0

> 韩信·虎贲组 | 2026-05-19
> 基于 Layer-Scanner 全层扫描结论

## 结论

**立即替换 CodeBERT → ModernBERT-base**

| 维度 | CodeBERT | ModernBERT-base | 提升 |
|------|----------|-----------------|------|
| 序列长度 | 512 | **8192** | 16× |
| 参数量 | 125M | 149M | ~1.2× |
| 训练数据 | 代码专用 | 2T token（含代码） | 更多样 |
| 层数 | 12 | **22** | 1.8× |
| 隐维度 | 768 | 768 | 相同 |
| License | MIT | Apache 2.0 | ✅ |

## 推荐提取方案

```
最佳层：Layer 1（综合分 0.8014）
备选层：Layer 0（综合分 0.7342）
深层备选：Layer 15（综合分 0.5129，用于抽象语义）

策略：Layer 1 提取代码语义基元 → FSQ 量化 → 编码
      必要时拼接 Layer 0+1 或 Layer 1+15 的多尺度表示
```

## 集成步骤

1. `pip install transformers`（已有）
2. 替换 `ita/src/encoder.py` 中模型加载：`RobertaModel` → `AutoModel`
3. 模型ID：`answerdotai/ModernBERT-base`
4. 提取层改为 Layer 1（而非默认最后一层）
5. 回归测试全量重跑

## 风险

- ModernBERT 对 Python 代码的 tokenizer 覆盖率需验证
- Layer 1 的 FSQ 量化效果需实测（非仅余弦相似度）

*文件：ita/docs/modernbert-integration-path.md*
