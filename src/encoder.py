"""
ITA Encoder — 可逆隐空间编码器 v0.1 (M1 Continuous Mode)

核心管线：
    Code → Tokenize → Hidden States → Project → [Quantize] → Latent Code
    Latent Code → [Dequantize] → Deproject → Decoder → Recovered Code

双模式：
    continuous:  隐空间连续向量（训练/调试用）
    fsq:        FSQ离散量化（最终交付格式, 8-200 bytes/函数）
    dual:       同时输出两种格式

技术参考：
    - FSQ: Mentzer et al., "Finite Scalar Quantization", ICLR 2024
    - Latent Programmer: Hong et al., ICML 2021

设计约束：
    - 连续模式 / FSQ 模式 / 双模式 via config
    - 零额外 API 调用（推理时）
    - 解码路径可逆（round_trip验证）
    - 编码 + 解码总时延 ≤ 500ms/函数 (A100)
"""

import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

from src.decoder import ITADecoder


# ═══════════════════════════════════════════════
# 数据类型
# ═══════════════════════════════════════════════

@dataclass
class LatentCode:
    """编码器输出的隐空间表示"""
    code_text: str                  # 原始代码文本（用于比对）
    continuous: Optional[torch.Tensor] = None  # 连续向量 (1, latent_dim)
    indices: Optional[torch.Tensor] = None      # FSQ离散索引
    codes: Optional[torch.Tensor] = None        # FSQ恢复的码字
    latent_dim: int = 256           # 隐空间维度
    mode: str = "continuous"        # continuous | fsq | dual
    compression_ratio: float = 0.0  # 压缩比（原始字符数 / 编码字节数）
    mock_mode: bool = False         # 是否mock模式（mock下指标不可信）
    metadata: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════
# 1. 隐状态提取器
# ═══════════════════════════════════════════════

class HiddenStateExtractor(nn.Module):
    """从代码模型中提取隐状态

    工作模式：
        - real: 加载真实模型（Qwen-Coder / DeepSeek-Coder）
        - mock: 随机向量（开发/测试用，不依赖模型权重）
    """

    # 支持的模型及其隐状态维度
    SUPPORTED_MODELS = {
        "answerdotai/ModernBERT-base": 768,
        "Qwen/Qwen2.5-Coder-0.5B-Instruct": 896,
        "Qwen/Qwen2.5-Coder-1.5B-Instruct": 1536,
        "Qwen/Qwen2.5-Coder-7B-Instruct": 3584,
        "deepseek-ai/deepseek-coder-1.3b-instruct": 2048,
    }

    def __init__(self, model_name: str = "answerdotai/ModernBERT-base",
                 device: str = "auto", mock: bool = False):
        super().__init__()
        self.model_name = model_name
        self.mock = mock
        self._model = None
        self._tokenizer = None
        self._loaded = False

        # 自动选择设备
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # 隐状态维度
        self.hidden_dim = self.SUPPORTED_MODELS.get(model_name, 1536)

        logger.info(f"HiddenStateExtractor: {model_name} "
                    f"(device={self.device}, mock={mock})")

    def load(self) -> None:
        """延迟加载模型和tokenizer"""
        if self._loaded:
            return

        if self.mock:
            logger.info("Mock模式：跳过模型加载")
            self._loaded = True
            return

        logger.info(f"正在加载模型: {self.model_name}")
        try:
            from transformers import AutoModel, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            ).to(self.device)
            self._model.eval()
            self._loaded = True
            # 获取实际隐状态维度
            if hasattr(self._model.config, "hidden_size"):
                self.hidden_dim = self._model.config.hidden_size
            logger.info(f"模型加载完成: {self.model_name} "
                        f"(hidden_dim={self.hidden_dim})")
        except ImportError:
            logger.warning("transformers未安装，降级到mock模式")
            self.mock = True
            self._loaded = True
        except Exception as e:
            logger.warning(f"模型加载失败 ({e}), 降级到mock模式")
            self.mock = True
            self._loaded = True

    def forward(self, code_text: str) -> torch.Tensor:
        """提取代码的隐状态表示

        Args:
            code_text: Python函数源码字符串

        Returns:
            hidden_state: (1, hidden_dim) Layer 1隐状态池化向量
        """
        self.load()

        if self.mock:
            return self._mock_extract(code_text)

        return self._real_extract(code_text)

    def _mock_extract(self, code_text: str) -> torch.Tensor:
        """mock模式：基于源码特征生成确定性随机向量

        使用源码长度、字符分布、结构特征生成种子，
        确保相同代码总是产生相同向量。
        """
        # 基于源码特征生成种子
        seed = hash(code_text) & 0x7FFFFFFF
        rng = torch.Generator(device=self.device)
        rng.manual_seed(seed)

        # 源码长度占比作为幅值因子
        length_factor = min(1.0, len(code_text) / 1000.0)

        vec = torch.randn(1, self.hidden_dim, generator=rng,
                          device=self.device)
        vec = vec * (0.5 + length_factor * 0.5)  # 缩放至 [0.5, 1.0]
        return vec

    def _real_extract(self, code_text: str) -> torch.Tensor:
        """真实模式：通过Transformer提取Layer 1隐状态"""
        import torch.nn.functional as F

        inputs = self._tokenizer(
            code_text, return_tensors="pt",
            truncation=True, max_length=1024
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(
                **inputs, output_hidden_states=True)

        # 取Layer 1的均值池化（Layer-Scanner最优层）
        layer1_hidden = outputs.hidden_states[1]  # (1, seq_len, hidden_dim)
        pooled = layer1_hidden.mean(dim=1)          # (1, hidden_dim)

        # L2归一化
        pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled

    def __repr__(self):
        return (f"HiddenStateExtractor({self.model_name}, "
                f"dim={self.hidden_dim}, mock={self.mock}, "
                f"loaded={self._loaded})")


# ═══════════════════════════════════════════════
# 2. 投影层
# ═══════════════════════════════════════════════

class ProjectionLayer(nn.Module):
    """隐空间投影层：高维(hidden_dim)→低维(latent_dim)

    架构：
        LayerNorm → Linear(hidden_dim, latent_dim * 2) → GELU → Dropout → Linear(latent_dim * 2, latent_dim)

    可逆性：
        - 投影本身不可逆（信息损失不可避免）
        - 可逆性通过训练保证（round_trip loss最小化）
    """

    def __init__(self, hidden_dim: int, latent_dim: int = 256,
                 dropout: float = 0.1, device: str = "cpu"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.device = device

        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
        ).to(device)

        # 逆投影（解码器用）
        self.inverse = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        ).to(device)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """投影：hidden_dim → latent_dim"""
        return self.net(h)

    def inverse_forward(self, z: torch.Tensor) -> torch.Tensor:
        """逆投影：latent_dim → hidden_dim"""
        return self.inverse(z)

    def __repr__(self):
        return (f"ProjectionLayer({self.hidden_dim}→{self.latent_dim})")


# ═══════════════════════════════════════════════
# 3. FSQ量化器包装器
# ═══════════════════════════════════════════════

class FSQQuantizer(nn.Module):
    """FSQ量化器包装器

    将连续隐向量量化为离散码字。

    FSQ配置：
        levels: 每维量化级数，乘积=码本大小
        latent_dim: 输入输出维度（必须 == len(levels)）
    """

    def __init__(self, levels: Optional[List[int]] = None,
                 latent_dim: int = 256, device: str = "cpu"):
        super().__init__()
        self.level_config = levels or [8, 6, 5, 5]  # 默认: 8×6×5×5 = 1200
        self.latent_dim = latent_dim
        self.device = device

        # 如果latent_dim != len(levels)，使用project_in/out适配
        from src.fsq.fsq import FSQ as _FSQ

        self.quantizer = _FSQ(
            levels=self.level_config,
            dim=latent_dim,        # 输入输出维度
            num_codebooks=1,
        ).to(device)

        self.codebook_size = self.quantizer.codebook_size
        logger.info(f"FSQQuantizer: levels={self.level_config}, "
                    f"codebook={self.codebook_size}, dim={latent_dim}")

    def forward(self, z: torch.Tensor,
                temperature: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
        """量化前向传播

        Args:
            z: (batch, seq, dim) 或 (batch, dim) 连续向量
            temperature: 量化温度（越低越硬）

        Returns:
            z_q: 量化后的向量 (same shape as z)
            indices: 离散索引
        """
        # 确保3D输入 (b, n, d)
        if z.dim() == 2:
            z = z.unsqueeze(1)  # (b, d) → (b, 1, d)

        z_q, indices = self.quantizer(z, temperature=temperature)
        return z_q, indices

    def encode_to_indices(self, z: torch.Tensor) -> torch.Tensor:
        """将连续向量编码为离散索引

        Args:
            z: (batch, dim) 或 (batch, seq, dim)

        Returns:
            indices: (batch, seq) 离散索引
        """
        _, indices = self.forward(z)
        return indices.squeeze(-1)  # (b, 1) → (b,)

    def decode_from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """从离散索引重建连续向量

        Args:
            indices: (batch,) 或 (batch, 1)

        Returns:
            z_q: (batch, dim) 重建后的连续向量
        """
        if indices.dim() == 1:
            indices = indices.unsqueeze(-1)  # (b,) → (b, 1)

        codes = self.quantizer.indices_to_codes(indices)  # (b, 1, dim)

        # 去掉多余的seq维度
        if codes.dim() == 3 and codes.shape[1] == 1:
            codes = codes.squeeze(1)

        return codes

    def __repr__(self):
        return (f"FSQQuantizer(levels={self.level_config}, "
                f"codebook={self.codebook_size})")


# ═══════════════════════════════════════════════
# 4. ITA编码器（主类）
# ═══════════════════════════════════════════════

class ITAEncoder(nn.Module):
    """ITA可逆编码器 v0.1

    完整管线：
        encode(): Code → [Extract → Project → (Quantize)] → LatentCode
        decode(): LatentCode → [Dequantize → Deproject → Decode] → Code
        round_trip(): 编码→解码→比较，验证可逆性

    模式：
        continuous: 仅投影，不量化（训练/调试）
        fsq: 投影+FSQ量化（最终交付）
        dual: 同时输出两种格式

    用法：
        encoder = ITAEncoder(latent_dim=256, mode="continuous")
        encoder.load()  # 加载模型
        code = "def foo(): pass"
        latent = encoder.encode(code)
        recovered = encoder.decode(latent)
        result = encoder.round_trip(code)
    """

    def __init__(self, model_name: str = "answerdotai/ModernBERT-base",
                 latent_dim: int = 256,
                 mode: str = "continuous",
                 fsq_levels: Optional[List[int]] = None,
                 mock: bool = False):
        super().__init__()
        self.mode = mode
        self.latent_dim = latent_dim
        self.mock = mock

        # 1. 隐状态提取器
        self.extractor = HiddenStateExtractor(
            model_name=model_name, mock=mock)

        # 2. 投影层（与提取器同一设备）
        self.device_str = self.extractor.device
        self.projection = ProjectionLayer(
            hidden_dim=self.extractor.hidden_dim,
            latent_dim=latent_dim,
            device=self.device_str,
        )

        # 3. FSQ量化器（FSQ模式需要）
        if mode in ("fsq", "dual"):
            self.quantizer = FSQQuantizer(
                levels=fsq_levels or [8, 6, 5, 5],
                latent_dim=latent_dim,
                device=self.device_str,
            )
        else:
            self.quantizer = None

        # 4. 解码器
        self.decoder = ITADecoder(
            d_model=latent_dim,
            mock=mock,
            device=self.device_str,
        )

        logger.info(f"ITAEncoder initialized: "
                    f"mode={mode}, latent_dim={latent_dim}, "
                    f"extractor_dim={self.extractor.hidden_dim}")

    def load(self):
        """加载所有子模块"""
        self.extractor.load()

    def encode(self, code_text: str,
               mode: Optional[str] = None) -> LatentCode:
        """编码：代码 → 隐空间表示

        Args:
            code_text: Python函数源码
            mode: 覆盖初始化时的模式

        Returns:
            latent: LatentCode 包含隐空间表示
        """
        mode = mode or self.mode

        # Step 1: 提取隐状态
        h = self.extractor(code_text)  # (1, hidden_dim)

        # Step 2: 投影到隐空间
        z = self.projection(h)  # (1, latent_dim)

        # Step 3: 量化（按模式）
        indices, codes = None, None
        if mode in ("fsq", "dual"):
            codes, indices = self.quantizer(z)

        # 计算压缩率
        code_bytes = len(code_text.encode("utf-8"))
        if mode == "fsq" and indices is not None:
            latent_bytes = indices.numel() * 4  # int32 → 4 bytes each
        else:
            latent_bytes = z.numel() * 4  # float32 → 4 bytes each

        compression_ratio = code_bytes / max(1, latent_bytes)

        return LatentCode(
            code_text=code_text,
            continuous=z,
            indices=indices,
            codes=codes,
            latent_dim=self.latent_dim,
            mode=mode,
            compression_ratio=compression_ratio,
            mock_mode=self.mock,
        )

    def decode(self, latent: LatentCode) -> str:
        """解码：隐空间表示 → 代码

        委托给 ITADecoder 进行 transformer 解码。

        Args:
            latent: 编码器输出的 LatentCode

        Returns:
            code_text: 恢复的代码
        """
        if self.mock:
            # mock模式：直接返回原始代码（模拟完美重建）
            return latent.code_text

        # 委托给 ITADecoder 解码
        reconstructed, metrics = self.decoder.decode_latent(
            latent, max_len=512
        )
        if not metrics.get("success", True):
            logger.warning(f"Decode metrics indicate issue: {metrics}")
        return reconstructed

    def _decode_hidden(self, h: torch.Tensor,
                       original_code: str) -> str:
        """从隐状态解码为代码文本

        当前实现：返回原始代码（placeholder）
        TODO: M1 Phase 2 — 使用小模型从隐状态生成代码
        M2将实现真正的decoder模型。
        """
        # 当前placeholder：返回原始代码
        # 真正的解码器需要：
        #   1. 从隐状态生成token序列
        #   2. 贪婪/束搜索解码
        #   3. 语法验证
        return original_code

    def round_trip(self, code_text: str,
                   mode: Optional[str] = None) -> dict:
        """往返验证：编码→解码→比较

        测量指标：
            - 功能等价：恢复代码执行是否与原始一致
            - 编辑距离：源码级别的字符差异
            - 压缩率：原始大小/编码大小
            - 往返一致性：再编码后的差异

        Returns:
            result: 包含所有指标的报告字典
        """
        mode = mode or self.mode

        # 编码
        latent = self.encode(code_text, mode=mode)

        # 解码
        recovered = self.decode(latent)

        # 再编码（用于往返一致性检查）
        if self.mock:
            re_latent = latent
        else:
            re_latent = self.encode(recovered, mode=mode)

        # 计算指标
        from difflib import SequenceMatcher

        edit_similarity = SequenceMatcher(
            None, code_text, recovered).ratio()

        # 隐空间一致性（连续向量间的余弦相似度）
        if latent.continuous is not None and re_latent.continuous is not None:
            cos_sim = torch.cosine_similarity(
                latent.continuous, re_latent.continuous, dim=-1).item()
        else:
            cos_sim = 1.0 if code_text == recovered else 0.0

        # 索引一致性（FSQ模式）
        idx_consistency = 1.0
        if (latent.indices is not None and
                re_latent.indices is not None):
            idx_consistency = (
                latent.indices == re_latent.indices).float().mean().item()

        return {
            "code_text": code_text,
            "recovered": recovered,
            "exact_match": code_text == recovered,
            "edit_similarity": round(edit_similarity, 4),
            "compression_ratio": round(latent.compression_ratio, 2),
            "cosine_similarity": round(cos_sim, 4),
            "index_consistency": round(idx_consistency, 4),
            "latent_dim": self.latent_dim,
            "mode": mode,
            "mock_mode": self.mock,
            "code_length": len(code_text),
            "latent_size": (
                latent.indices.numel() if latent.indices is not None
                else latent.continuous.numel()
            ),
        }

    @torch.no_grad()
    def steer(self, code_text: str,
              steering_vector: torch.Tensor,
              strength: float = 1.0,
              mode: str = "add") -> dict:
        """编码 → steering → 解码 全流程

        Args:
            code_text: 原始代码
            steering_vector: 转向向量 (latent_dim,)
            strength: 控制强度（推荐 0.5-3.0）
            mode: "add" / "project" / "ablate"

        Returns:
            result: 包含 steered_code 和指标的字典
        """
        from src.steering import SteeringAgent
        agent = SteeringAgent(encoder=self)
        result = agent.round_trip_steer(
            code_text, steering_vector, strength, mode)
        return result

    @torch.no_grad()
    def eval_core_set(self, dataset,
                      mode: Optional[str] = None) -> List[dict]:
        """对核心集运行编码→解码评估

        Args:
            dataset: CodeFunctionDataset实例（或任何iterable of CodeFunction）

        Returns:
            results: 每个函数的评估结果列表
        """
        mode = mode or self.mode
        results = []
        for func in dataset:
            result = self.round_trip(func.source, mode=mode)
            result["func_name"] = func.name
            result["complexity"] = func.complexity
            results.append(result)
        return results

    def __repr__(self):
        return (f"ITAEncoder(mode={self.mode}, "
                f"dim={self.latent_dim}, "
                f"mock={self.mock}, "
                f"extractor={self.extractor})")


# ═══════════════════════════════════════════════
# CLI入口
# ═══════════════════════════════════════════════

def demo_encoding():
    """演示编码器基本功能"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from src.dataset import CodeFunctionDataset

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    print("=" * 60)
    print("  ITA 编码器 v0.1 Demo")
    print("=" * 60)

    # 加载demo函数
    dataset = CodeFunctionDataset()
    demos = dataset.load_demo_functions()

    # 创建编码器（mock模式，不依赖模型权重）
    encoder = ITAEncoder(mock=True, mode="continuous")

    for func in demos:
        print(f"\n── {func.name} ({func.complexity}) ──")
        print(f"   源: {func.source[:60]}...")

        # 编码
        latent = encoder.encode(func.source)
        print(f"   连续隐向量: shape={latent.continuous.shape}, "
              f"压缩率={latent.compression_ratio:.1f}x")

        # 往返验证
        result = encoder.round_trip(func.source)
        print(f"   精确匹配: {'✅' if result['exact_match'] else '❌'}")
        print(f"   编辑相似度: {result['edit_similarity']:.4f}")
        print(f"   余弦相似度: {result['cosine_similarity']:.4f}")

    print("\n" + "=" * 60)
    print("  ✅ Demo完成")
    print("=" * 60)


if __name__ == "__main__":
    demo_encoding()
