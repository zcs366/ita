"""
ITA-FSQ-Engine — 标准化编解码引擎

提供统一接口：
    encode(code)       → latent / compressed representation
    decode(latent)     → recovered code text
    verify(code)       → round-trip verification report
    health_check()     → engine self-diagnostics and status

内置功能：
    - iFSQ分布感知转换（soft rounding STE）
    - Mock模式（不加载真实模型时的确定性随机模拟）
    - 连续/离散双模式切换

设计依赖：
    复用 encoder.py (ITAEncoder, LatentCode, HiddenStateExtractor,
                    ProjectionLayer, FSQQuantizer)
    复用 decoder.py (ITADecoder)
    复用 fsq/ (FSQ, soft_round_ste)

用法示例：
    from src.ita_fsq_engine import ITAFSQEngine

    engine = ITAFSQEngine(mode="continuous", mock=True)
    latent = engine.encode("def foo(): return 42")
    code   = engine.decode(latent)
    report = engine.verify("def foo(): return 42")
    status = engine.health_check()
"""

import logging
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Union, Any

import torch

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 类型定义
# ──────────────────────────────────────────────────────────────

@dataclass
class EngineResult:
    """ITA-FSQ-Engine 的统一返回类型"""
    success: bool = True
    code_text: str = ""
    recovered_text: str = ""
    latent: Optional[Any] = None          # LatentCode object
    mode: str = "continuous"
    mock: bool = False
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class HealthStatus:
    """引擎健康状态快照"""
    engine_ready: bool = False
    encoder_ready: bool = False
    decoder_ready: bool = False
    quantizer_ready: bool = False
    mode: str = "continuous"
    mock: bool = False
    torch_version: str = ""
    cuda_available: bool = False
    device: str = "cpu"
    latent_dim: int = 256
    codebook_size: Optional[int] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────
# iFSQ 分布感知转换（独立工具函数）
# ──────────────────────────────────────────────────────────────

def ifsq_distribution_aware_transform(
    z: torch.Tensor,
    levels: List[int],
    temperature: float = 0.1,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """iFSQ分布感知离散化转换

    内嵌 soft_round_ste 的分布感知变体：
      1. 对输入 z 进行 tanh 限幅（bound）
      2. 根据量化级数 levels 自适应缩放
      3. 使用 soft_round_ste 进行可微量化
      4. 返回量化后向量及离散索引

    与 FSQ.quantize / FSQ.codes_to_indices 等价但无 nn.Module 包装，
    适合直接推理和测试。

    Args:
        z: 连续向量 (..., dim), dim == len(levels)
        levels: 每维量化级数
        temperature: soft rounding 温度（越低越硬）
        scale: 缩放因子（None 时自动计算）

    Returns:
        z_q: 量化后向量，与 z 同形
        indices: 离散索引 (...,)
    """
    from src.fsq.fsq import soft_round_ste

    dim = z.shape[-1]
    assert dim == len(levels), (
        f"z的最后维度 ({dim}) 必须与 levels 长度 ({len(levels)}) 一致"
    )

    _levels = torch.tensor(levels, dtype=torch.int32, device=z.device)
    _basis = torch.cumprod(
        torch.tensor([1] + levels[:-1], dtype=torch.int32, device=z.device),
        dim=0,
    )

    # Bound: 将 z 限幅到量化区间内
    eps = 1e-3
    half_l = (_levels - 1) * (1 - eps) / 2
    offset = torch.where(_levels % 2 == 0, 0.5, 0.0)
    shift = (offset / half_l).tan()
    z_bound = (z + shift).tanh() * half_l - offset

    # 分布感知缩放: 根据 levels 分布自动调整温度
    if scale is not None:
        adaptive_temp = temperature * scale
    else:
        # 默认：levels 范围越大，温度越低（更硬）
        level_range = (_levels.max() - _levels.min()).float()
        adaptive_temp = temperature * (1.0 / (1.0 + 0.1 * level_range))

    # Soft rounding
    z_quantized = soft_round_ste(z_bound, temperature=adaptive_temp)

    # 缩放到非负整数空间计算索引
    half_width = _levels // 2
    half_width_safe = half_width.clone()
    half_width_safe[half_width_safe == 0] = 1
    z_shifted = (z_quantized * half_width_safe.float()) + half_width_safe.float()
    indices_unclamped = (z_shifted * _basis.float()).sum(dim=-1).to(torch.int32)
    # 确保索引在 [0, codebook_size) 范围内
    codebook_size = _levels.prod().item()
    indices = indices_unclamped.clamp(0, codebook_size - 1)

    # 归一化回 [-1, 1]
    half_width_safe = half_width.clone()
    half_width_safe[half_width_safe == 0] = 1
    z_q = z_quantized / half_width_safe.float()

    return z_q, indices


# ──────────────────────────────────────────────────────────────
# 引擎配置
# ──────────────────────────────────────────────────────────────

@dataclass
class EngineConfig:
    """ITA-FSQ-Engine 配置"""
    mode: str = "continuous"                      # continuous | fsq | dual
    latent_dim: int = 256                          # 隐空间维度
    fsq_levels: Optional[List[int]] = None         # FSQ量化级数
    model_name: str = "answerdotai/ModernBERT-base"
    mock: bool = False                             # Mock模式开关
    device: str = "auto"                           # auto | cpu | cuda
    decoder_vocab_size: int = 4096
    temperature: float = 0.1                       # soft rounding温度
    enable_distribution_aware: bool = True          # iFSQ分布感知


# ──────────────────────────────────────────────────────────────
# ITA-FSQ-Engine 主类
# ──────────────────────────────────────────────────────────────

class ITAFSQEngine:
    """ITA-FSQ-Engine — 标准化编解码引擎

    统一接口封装了 ITAEncoder + ITADecoder + FSQQuantizer，
    提供 encode / decode / verify / health_check 四大方法。

    支持模式：
        continuous: 连续隐向量（训练/调试）
        fsq:        FSQ离散量化（最终交付）
        dual:       同时输出两种格式

    支持模式切换：
        engine.set_mode("fsq")  在运行时切换

    用法：
        engine = ITAFSQEngine(mode="continuous", mock=True)
        engine.encode("def f(): pass")
        engine.decode(latent)
        engine.verify("def f(): pass")
        engine.health_check()
    """

    def __init__(
        self,
        mode: str = "continuous",
        latent_dim: int = 256,
        fsq_levels: Optional[List[int]] = None,
        model_name: str = "answerdotai/ModernBERT-base",
        mock: bool = False,
        device: str = "auto",
        decoder_vocab_size: int = 4096,
        temperature: float = 0.1,
        enable_distribution_aware: bool = True,
    ):
        self.config = EngineConfig(
            mode=mode,
            latent_dim=latent_dim,
            fsq_levels=fsq_levels,
            model_name=model_name,
            mock=mock,
            device=device,
            decoder_vocab_size=decoder_vocab_size,
            temperature=temperature,
            enable_distribution_aware=enable_distribution_aware,
        )

        self._encoder = None
        self._decoder = None
        self._quantizer = None
        self._initialized = False
        self._load_errors: List[str] = []

        # 延迟初始化（load 时实际创建）
        logger.info(
            f"ITAFSQEngine created: mode={mode}, mock={mock}, "
            f"latent_dim={latent_dim}, device={device}"
        )

    # ── 初始化与生命周期 ──

    def load(self) -> bool:
        """初始化并加载所有子模块

        Returns:
            True 表示加载成功，False 表示降级到 mock
        """
        from src.encoder import ITAEncoder, FSQQuantizer
        from src.decoder import ITADecoder

        try:
            # 创建编码器（含 extractor + projection + quantizer）
            self._encoder = ITAEncoder(
                model_name=self.config.model_name,
                latent_dim=self.config.latent_dim,
                mode=self.config.mode,
                fsq_levels=self.config.fsq_levels,
                mock=self.config.mock,
            )

            # 加载编码器子模块
            self._encoder.load()

            # 创建解码器
            self._decoder = ITADecoder(
                d_model=self.config.latent_dim,
                vocab_size=self.config.decoder_vocab_size,
                mock=self.config.mock,
                device=self.config.device,
            )

            # 保留量化器引用（FSQ模式）
            self._quantizer = getattr(self._encoder, "quantizer", None)

            self._initialized = True
            logger.info("ITAFSQEngine loaded successfully")
            return True

        except Exception as e:
            self._load_errors.append(str(e))
            logger.warning(f"ITAFSQEngine load failed ({e}), falling back to mock")
            # 降级到 mock
            self.config.mock = True
            self._encoder = ITAEncoder(
                model_name=self.config.model_name,
                latent_dim=self.config.latent_dim,
                mode=self.config.mode,
                fsq_levels=self.config.fsq_levels,
                mock=True,
            )
            self._decoder = ITADecoder(
                d_model=self.config.latent_dim,
                vocab_size=self.config.decoder_vocab_size,
                mock=True,
                device=self.config.device,
            )
            self._quantizer = getattr(self._encoder, "quantizer", None)
            self._initialized = True
            return False

    @property
    def is_loaded(self) -> bool:
        """引擎是否已初始化"""
        return self._initialized

    @property
    def is_mock(self) -> bool:
        """是否运行在 mock 模式"""
        return self.config.mock

    @property
    def device(self) -> str:
        """当前设备"""
        if self._encoder is not None:
            return self._encoder.extractor.device
        return self.config.device if self.config.device != "auto" else "cpu"

    # ── 模式管理 ──

    def set_mode(self, mode: str) -> None:
        """运行时切换模式

        Args:
            mode: "continuous" | "fsq" | "dual"

        Raises:
            ValueError: 不支持的模式
        """
        valid_modes = ("continuous", "fsq", "dual")
        if mode not in valid_modes:
            raise ValueError(f"不支持的模式 '{mode}'，可选: {valid_modes}")

        old_mode = self.config.mode
        self.config.mode = mode

        # 如果切换涉及量化器，或引擎未初始化，需重建
        needs_quantizer = mode in ("fsq", "dual")
        had_quantizer = old_mode in ("fsq", "dual")

        if self._encoder is None:
            self.load()
        elif needs_quantizer != had_quantizer:
            logger.info(f"模式切换 {old_mode} → {mode}，重建编码器")
            self.load()

        logger.info(f"模式已切换: {old_mode} → {mode}")

    def get_mode(self) -> str:
        """获取当前模式"""
        return self.config.mode

    def get_available_modes(self) -> List[str]:
        """获取支持的模式列表"""
        return ["continuous", "fsq", "dual"]

    # ── 核心接口: encode ──

    def encode(
        self,
        code_text: str,
        mode: Optional[str] = None,
        **kwargs,
    ) -> EngineResult:
        """编码：代码文本 → 隐空间表示

        Args:
            code_text: Python函数源码
            mode: 覆盖当前模式（None=使用当前模式）
            **kwargs: 透传给底层编码器的额外参数

        Returns:
            EngineResult:
                - success: 是否成功
                - latent: LatentCode 对象
                - mode: 实际使用的模式
                - mock: 是否 mock 模式
                - metrics: 编码指标（压缩比、维度等）
        """
        if not self._initialized:
            self.load()

        mode = mode or self.config.mode
        self._encoder.eval()  # 确保 eval 模式以禁用 Dropout 等随机层

        if not code_text:
            return EngineResult(
                success=False,
                code_text="",
                mode=mode,
                mock=self.config.mock,
                error="输入代码为空",
            )

        try:
            # 调用 ITAEncoder.encode
            latent = self._encoder.encode(code_text, mode=mode)

            # 可选的 iFSQ 分布感知后处理（仅 FSQ 模式）
            if (
                self.config.enable_distribution_aware
                and mode == "fsq"
                and latent.continuous is not None
                and self.config.fsq_levels
            ):
                fsq_levels = self.config.fsq_levels
                z_cont = latent.continuous
                # 仅当 latent_dim 与 levels 长度匹配时做分布感知转换
                if z_cont.shape[-1] == len(fsq_levels):
                    z_q_da, indices_da = ifsq_distribution_aware_transform(
                        z_cont,
                        levels=fsq_levels,
                        temperature=self.config.temperature,
                    )
                    # 仅当未通过量化器获得索引时，使用分布感知结果
                    if latent.indices is None or self.config.mock:
                        latent.codes = z_q_da
                        latent.indices = indices_da

            metrics = {
                "compression_ratio": latent.compression_ratio,
                "latent_dim": latent.latent_dim,
                "mode": mode,
                "code_length": len(code_text),
                "latent_size": (
                    latent.indices.numel()
                    if latent.indices is not None
                    else latent.continuous.numel()
                ),
                "mock": self.config.mock,
            }

            return EngineResult(
                success=True,
                code_text=code_text,
                latent=latent,
                mode=mode,
                mock=self.config.mock,
                metrics=metrics,
            )

        except Exception as e:
            logger.error(f"编码失败: {e}", exc_info=True)
            return EngineResult(
                success=False,
                code_text=code_text,
                mode=mode,
                mock=self.config.mock,
                error=f"编码异常: {e}",
            )

    # ── 核心接口: decode ──

    def decode(
        self,
        latent: Any,
        max_len: int = 512,
        **kwargs,
    ) -> EngineResult:
        """解码：隐空间表示 → 代码文本

        Args:
            latent: LatentCode 对象（来自 encode 返回值）
            max_len: 最大生成长度
            **kwargs: 透传给底层解码器的额外参数

        Returns:
            EngineResult:
                - success: 是否成功
                - recovered_text: 恢复的代码文本
                - mode: 实际使用的模式
                - metrics: 解码指标
        """
        if not self._initialized:
            self.load()

        try:
            # 调用 ITADecoder.decode_latent
            recovered_text, decode_metrics = self._decoder.decode_latent(
                latent, max_len=max_len
            )

            metrics = {
                "decode_length": decode_metrics.get("length", 0),
                "truncated": decode_metrics.get("truncated", False),
                "success": decode_metrics.get("success", True),
                "mock": decode_metrics.get("mock", self.config.mock),
            }
            # 合并额外指标
            for k, v in decode_metrics.items():
                if k not in metrics:
                    metrics[k] = v

            return EngineResult(
                success=decode_metrics.get("success", True),
                code_text=latent.code_text if hasattr(latent, "code_text") else "",
                recovered_text=recovered_text,
                latent=latent,
                mode=getattr(latent, "mode", self.config.mode),
                mock=decode_metrics.get("mock", self.config.mock),
                metrics=metrics,
            )

        except Exception as e:
            logger.error(f"解码失败: {e}", exc_info=True)
            return EngineResult(
                success=False,
                code_text=latent.code_text if hasattr(latent, "code_text") else "",
                recovered_text="",
                latent=latent,
                mode=self.config.mode,
                mock=self.config.mock,
                error=f"解码异常: {e}",
            )

    # ── 核心接口: verify ──

    def verify(
        self,
        code_text: str,
        mode: Optional[str] = None,
        **kwargs,
    ) -> EngineResult:
        """验证：往返 (round-trip) 编解码一致性

        执行 encode → decode → compare 流程，报告：
            - 精确匹配率
            - 编辑相似度
            - 余弦相似度（隐空间）
            - 索引一致性（FSQ模式）
            - 压缩率

        Args:
            code_text: 待验证的代码文本
            mode: 编码模式（None=使用当前模式）
            **kwargs: 透传参数

        Returns:
            EngineResult:
                - success: 是否成功
                - code_text: 原始代码
                - recovered_text: 恢复的代码
                - mode: 使用模式
                - metrics: 完整验证指标
        """
        if not self._initialized:
            self.load()

        mode = mode or self.config.mode

        try:
            # 使用 ITAEncoder.round_trip 进行完整往返验证
            result = self._encoder.round_trip(code_text, mode=mode)

            metrics = {
                "exact_match": result.get("exact_match", False),
                "edit_similarity": result.get("edit_similarity", 0.0),
                "compression_ratio": result.get("compression_ratio", 0.0),
                "cosine_similarity": result.get("cosine_similarity", 0.0),
                "index_consistency": result.get("index_consistency", 0.0),
                "latent_dim": result.get("latent_dim", self.config.latent_dim),
                "code_length": result.get("code_length", len(code_text)),
                "latent_size": result.get("latent_size", 0),
                "mode": mode,
                "mock": self.config.mock,
            }

            return EngineResult(
                success=result.get("exact_match", False)
                or result.get("edit_similarity", 0) > 0.5,
                code_text=code_text,
                recovered_text=result.get("recovered", ""),
                mode=mode,
                mock=self.config.mock,
                metrics=metrics,
            )

        except Exception as e:
            logger.error(f"验证失败: {e}", exc_info=True)
            return EngineResult(
                success=False,
                code_text=code_text,
                recovered_text="",
                mode=mode,
                mock=self.config.mock,
                error=f"验证异常: {e}",
            )

    # ── 核心接口: health_check ──

    def health_check(self) -> HealthStatus:
        """引擎健康检查与自诊断

        检查项：
            1. 模块初始化状态
            2. PyTorch 环境
            3. 设备可用性
            4. 模式/配置一致性
            5. Mock 状态
            6. 编解码基础功能（encode + decode 是否不崩溃）

        Returns:
            HealthStatus: 包含完整诊断信息
        """
        status = HealthStatus(
            mode=self.config.mode,
            mock=self.config.mock,
            latent_dim=self.config.latent_dim,
            torch_version=torch.__version__,
            cuda_available=torch.cuda.is_available(),
            device=self.device,
        )

        # ── 1. 初始化状态 ──
        status.encoder_ready = self._encoder is not None
        status.decoder_ready = self._decoder is not None
        status.quantizer_ready = self._quantizer is not None

        if self._encoder is not None:
            try:
                # 编码器子模块就绪检查
                ext = getattr(self._encoder, "extractor", None)
                if ext is not None:
                    status.diagnostics["extractor_loaded"] = ext._loaded
                status.diagnostics["encoder_mode"] = self._encoder.mode
            except Exception as e:
                status.errors.append(f"编码器检查失败: {e}")
                status.encoder_ready = False

        if self._quantizer is not None:
            try:
                status.codebook_size = self._quantizer.codebook_size
                status.diagnostics["fsq_levels"] = self._quantizer.level_config
            except Exception as e:
                status.errors.append(f"量化器检查失败: {e}")
                status.quantizer_ready = False

        # ── 2. 加载错误记录 ──
        status.diagnostics["load_errors"] = list(self._load_errors)

        # ── 3. 基础功能验证 ──
        try:
            test_code = "def _ita_health_check(): return 1"
            encode_result = self.encode(test_code)
            status.diagnostics["encode_works"] = encode_result.success

            if encode_result.success and encode_result.latent is not None:
                decode_result = self.decode(encode_result.latent)
                status.diagnostics["decode_works"] = decode_result.success
        except Exception as e:
            status.errors.append(f"基础功能验证失败: {e}")
            status.diagnostics["encode_works"] = False
            status.diagnostics["decode_works"] = False

        # ── 4. 总体状态 ──
        status.engine_ready = (
            status.encoder_ready
            and status.decoder_ready
            and (self.config.mode == "continuous" or status.quantizer_ready)
            and len(status.errors) == 0
        )

        return status

    # ── 便捷方法 ──

    def encode_decode(
        self,
        code_text: str,
        mode: Optional[str] = None,
        **kwargs,
    ) -> EngineResult:
        """一键编解码（encode → decode）

        便捷方法，直接返回解码后的代码文本。

        Args:
            code_text: 待编码的代码
            mode: 编码模式

        Returns:
            EngineResult: 包含 recovered_text
        """
        encode_result = self.encode(code_text, mode=mode, **kwargs)
        if not encode_result.success or encode_result.latent is None:
            return encode_result

        return self.decode(encode_result.latent, **kwargs)

    def round_trip(
        self,
        code_text: str,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """往返验证（直接返回字典，兼容旧接口）

        Args:
            code_text: 待验证的代码
            mode: 编码模式

        Returns:
            dict: 与 ITAEncoder.round_trip 格式一致的结果字典
        """
        result = self.verify(code_text, mode=mode)
        return {
            "code_text": result.code_text,
            "recovered": result.recovered_text,
            "exact_match": result.metrics.get("exact_match", False),
            "edit_similarity": result.metrics.get("edit_similarity", 0.0),
            "compression_ratio": result.metrics.get("compression_ratio", 0.0),
            "cosine_similarity": result.metrics.get("cosine_similarity", 0.0),
            "index_consistency": result.metrics.get("index_consistency", 0.0),
            "latent_dim": result.metrics.get("latent_dim", self.config.latent_dim),
            "mode": result.mode,
            "mock_mode": self.config.mock,
            "code_length": result.metrics.get("code_length", 0),
            "latent_size": result.metrics.get("latent_size", 0),
            "success": result.success,
        }

    # ── 序列化 ──

    def get_config_dict(self) -> Dict[str, Any]:
        """获取引擎配置字典"""
        return {
            **asdict(self.config),
            "is_loaded": self._initialized,
            "device": self.device,
        }

    def __repr__(self) -> str:
        return (
            f"ITAFSQEngine(mode={self.config.mode}, "
            f"mock={self.config.mock}, "
            f"loaded={self._initialized}, "
            f"latent_dim={self.config.latent_dim})"
        )


# ──────────────────────────────────────────────────────────────
# CLI 快速验证
# ──────────────────────────────────────────────────────────────

def demo_engine():
    """演示 ITAFSQEngine 基本功能"""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    print("=" * 60)
    print("  ITA-FSQ-Engine Demo")
    print("=" * 60)

    # 创建引擎（mock模式）
    engine = ITAFSQEngine(mode="continuous", mock=True)

    print(f"\n引擎: {engine}")
    print(f"模式: {engine.get_mode()}")
    print(f"可用模式: {engine.get_available_modes()}")

    # 健康检查
    print("\n── 健康检查 ──")
    health = engine.health_check()
    print(f"  引擎就绪: {'✅' if health.engine_ready else '❌'}")
    print(f"  编码器:   {'✅' if health.encoder_ready else '❌'}")
    print(f"  解码器:   {'✅' if health.decoder_ready else '❌'}")
    print(f"  PyTorch:  {health.torch_version}")
    print(f"  CUDA:     {'✅' if health.cuda_available else '❌'}")

    # 编解码
    print("\n── 编码/解码 ──")
    code = "def hello(): print('hello world')"
    result = engine.encode(code)
    print(f"  编码: shape={result.latent.continuous.shape}, "
          f"压缩率={result.metrics['compression_ratio']:.1f}x")

    decoded = engine.decode(result.latent)
    print(f"  解码: {'✅' if decoded.recovered_text == code else '❌'}")
    print(f"  恢复: {decoded.recovered_text}")

    # 验证
    print("\n── 验证 ──")
    v = engine.verify(code)
    print(f"  精确匹配: {'✅' if v.metrics['exact_match'] else '❌'}")
    print(f"  编辑相似度: {v.metrics['edit_similarity']:.4f}")
    print(f"  余弦相似度: {v.metrics['cosine_similarity']:.4f}")
    print(f"  压缩比: {v.metrics['compression_ratio']:.1f}x")

    # 模式切换
    print("\n── 模式切换 ──")
    engine.set_mode("fsq")
    print(f"  切换到: {engine.get_mode()}")
    v_fsq = engine.verify(code, mode="fsq")
    print(f"  FSQ验证: 索引一致性={v_fsq.metrics['index_consistency']:.4f}")

    engine.set_mode("continuous")
    print(f"  切回: {engine.get_mode()}")

    print("\n" + "=" * 60)
    print("  ✅ Engine Demo 完成")
    print("=" * 60)


if __name__ == "__main__":
    demo_engine()
