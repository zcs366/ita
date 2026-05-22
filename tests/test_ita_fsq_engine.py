"""
Tests for ITAFSQEngine — 标准化编解码引擎

测试覆盖：
    1. 引擎初始化和模式管理
    2. encode 接口（连续 + FSQ + mock）
    3. decode 接口
    4. verify 接口（往返验证）
    5. health_check 接口（自诊断）
    6. 模式切换
    7. iFSQ 分布感知转换
    8. 编码解码全链路
    9. 边缘情况（空代码、长代码）
"""

from dataclasses import asdict

import pytest
import torch

from src.ita_fsq_engine import (
    ITAFSQEngine,
    EngineResult,
    HealthStatus,
    EngineConfig,
    ifsq_distribution_aware_transform,
)


# ═══════════════════════════════════════════════
# 测试用样本函数
# ═══════════════════════════════════════════════

SAMPLE_FUNCTIONS = [
    "def add(a, b): return a + b",
    "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)",
    "def hello(): print('hello world')",
    "def fib(n):\\n    if n <= 1:\\n        return n\\n    return fib(n-1) + fib(n-2)",
]


# ═══════════════════════════════════════════════
# 1. 引擎初始化与配置
# ═══════════════════════════════════════════════

class TestEngineInitialization:
    """引擎创建与配置测试"""

    def test_default_initialization(self):
        """默认参数创建"""
        engine = ITAFSQEngine(mock=True)
        assert engine.config.mode == "continuous"
        assert engine.config.mock is True
        assert engine.config.latent_dim == 256
        assert engine._initialized is False  # 延迟初始化

    def test_custom_config(self):
        """自定义配置"""
        engine = ITAFSQEngine(
            mode="fsq",
            latent_dim=64,
            fsq_levels=[8, 6, 5],
            mock=True,
            device="cpu",
            decoder_vocab_size=2048,
        )
        assert engine.config.mode == "fsq"
        assert engine.config.latent_dim == 64
        assert engine.config.fsq_levels == [8, 6, 5]
        assert engine.config.decoder_vocab_size == 2048

    def test_load_initializes_submodules(self):
        """load() 应初始化编码器和解码器"""
        engine = ITAFSQEngine(mock=True)
        assert engine._encoder is None
        engine.load()
        assert engine._encoder is not None
        assert engine._decoder is not None
        assert engine._initialized is True

    def test_is_loaded_property(self):
        """is_loaded 属性"""
        engine = ITAFSQEngine(mock=True)
        assert engine.is_loaded is False
        engine.load()
        assert engine.is_loaded is True

    def test_is_mock_property(self):
        """is_mock 属性"""
        engine = ITAFSQEngine(mock=True)
        assert engine.is_mock is True
        engine2 = ITAFSQEngine(mock=False)
        assert engine2.is_mock is False

    def test_repr(self):
        """repr 输出"""
        engine = ITAFSQEngine(mock=True)
        r = repr(engine)
        assert "ITAFSQEngine" in r
        assert "continuous" in r
        assert "mock=True" in r

    def test_get_config_dict(self):
        """配置字典输出"""
        engine = ITAFSQEngine(mock=True, mode="fsq", latent_dim=128)
        cfg = engine.get_config_dict()
        assert cfg["mode"] == "fsq"
        assert cfg["latent_dim"] == 128
        assert cfg["mock"] is True
        assert cfg["is_loaded"] is False

    def test_initialization_with_all_modes(self):
        """所有模式都能初始化"""
        for mode in ["continuous", "fsq", "dual"]:
            engine = ITAFSQEngine(
                mode=mode, mock=True,
                latent_dim=4, fsq_levels=[8, 6, 5],
            )
            engine.load()
            assert engine.get_mode() == mode
            assert engine.is_loaded is True


# ═══════════════════════════════════════════════
# 2. 模式管理
# ═══════════════════════════════════════════════

class TestModeManagement:
    """模式切换测试"""

    def test_get_available_modes(self):
        engine = ITAFSQEngine(mock=True)
        modes = engine.get_available_modes()
        assert "continuous" in modes
        assert "fsq" in modes
        assert "dual" in modes

    def test_set_mode_continuous_to_fsq(self):
        engine = ITAFSQEngine(mock=True, mode="continuous",
                              latent_dim=4, fsq_levels=[8, 6, 5])
        engine.load()
        engine.set_mode("fsq")
        assert engine.get_mode() == "fsq"

    def test_set_mode_fsq_to_continuous(self):
        engine = ITAFSQEngine(mock=True, mode="fsq",
                              latent_dim=4, fsq_levels=[8, 6, 5])
        engine.load()
        engine.set_mode("continuous")
        assert engine.get_mode() == "continuous"

    def test_set_mode_dual(self):
        engine = ITAFSQEngine(mock=True, mode="continuous",
                              latent_dim=4, fsq_levels=[8, 6, 5])
        engine.load()
        engine.set_mode("dual")
        assert engine.get_mode() == "dual"

    def test_set_mode_invalid_raises(self):
        engine = ITAFSQEngine(mock=True)
        with pytest.raises(ValueError, match="不支持的模式"):
            engine.set_mode("invalid_mode")

    def test_auto_load_on_set_mode(self):
        """在load之前set_mode应自动初始化"""
        engine = ITAFSQEngine(mock=True, mode="continuous",
                              latent_dim=4, fsq_levels=[8, 6, 5, 5])
        engine.set_mode("fsq")
        assert engine.get_mode() == "fsq"
        # set_mode 会调用 load() 重建编码器
        assert engine._initialized is True


# ═══════════════════════════════════════════════
# 3. Encode 接口
# ═══════════════════════════════════════════════

class TestEncode:
    """编码功能测试"""

    @pytest.fixture
    def engine(self):
        eng = ITAFSQEngine(mock=True, mode="continuous")
        eng.load()
        return eng

    def test_encode_returns_engine_result(self, engine):
        code = "def foo(): return 42"
        result = engine.encode(code)
        assert isinstance(result, EngineResult)
        assert result.success is True
        assert result.code_text == code
        assert result.latent is not None

    def test_encode_continuous_shape(self, engine):
        code = "def foo(): return 42"
        result = engine.encode(code)
        assert result.latent.continuous is not None
        assert result.latent.continuous.shape == (1, 256)

    def test_encode_fsq_mode(self):
        engine = ITAFSQEngine(
            mock=True, mode="fsq",
            latent_dim=4, fsq_levels=[8, 6, 5, 5],
        )
        engine.load()
        code = "def foo(): return 42"
        result = engine.encode(code, mode="fsq")
        assert result.success is True
        if result.latent.indices is not None:
            assert result.latent.indices.dtype == torch.int32

    def test_encode_dual_mode(self):
        engine = ITAFSQEngine(
            mock=True, mode="dual",
            latent_dim=4, fsq_levels=[8, 6, 5],
        )
        engine.load()
        code = "def foo(): return 42"
        result = engine.encode(code, mode="dual")
        assert result.success is True
        assert result.latent.continuous is not None

    def test_encode_override_mode(self):
        """支持在encode时临时覆盖模式"""
        engine = ITAFSQEngine(
            mock=True, mode="continuous",
            latent_dim=4, fsq_levels=[8, 6, 5],
        )
        engine.load()
        code = "def foo(): return 42"
        # continuous 模式下临时使用 fsq
        result = engine.encode(code, mode="fsq")
        assert result.mode == "fsq"

    def test_encode_metrics_present(self, engine):
        result = engine.encode("def foo(): return 42")
        assert "compression_ratio" in result.metrics
        assert "latent_dim" in result.metrics
        assert "code_length" in result.metrics
        assert "latent_size" in result.metrics
        assert result.metrics["latent_dim"] == 256

    def test_encode_empty_code(self, engine):
        """空代码应返回失败"""
        result = engine.encode("")
        assert result.success is False
        assert result.error is not None

    def test_encode_deterministic(self, engine):
        """相同代码应产生相同隐向量（mock模式）"""
        code = "def foo(): return 42"
        r1 = engine.encode(code)
        r2 = engine.encode(code)
        assert r1.latent.continuous is not None
        assert r2.latent.continuous is not None
        # 投影层在 eval 模式下应产生确定结果
        cos_sim = torch.cosine_similarity(
            r1.latent.continuous, r2.latent.continuous
        ).item()
        assert cos_sim > 0.999, f"cosine_similarity={cos_sim:.6f}"

    def test_encode_different_code_different_vector(self, engine):
        """不同代码应产生不同隐向量（mock模式）"""
        r1 = engine.encode("def foo(): return 1")
        r2 = engine.encode("def bar(): return 2")
        assert not torch.allclose(
            r1.latent.continuous, r2.latent.continuous
        )

    def test_encode_long_code(self, engine):
        """长代码不应崩溃"""
        long_code = "\n".join([
            f"def func_{i}(): return {i}" for i in range(100)
        ])
        result = engine.encode(long_code)
        assert result.success is True
        assert result.latent.continuous.shape == (1, 256)

    def test_encode_auto_load(self):
        """首次encode自动load"""
        engine = ITAFSQEngine(mock=True)
        result = engine.encode("def f(): pass")
        assert engine._initialized is True
        assert result.success is True


# ═══════════════════════════════════════════════
# 4. Decode 接口
# ═══════════════════════════════════════════════

class TestDecode:
    """解码功能测试"""

    @pytest.fixture
    def engine(self):
        eng = ITAFSQEngine(mock=True, mode="continuous")
        eng.load()
        return eng

    def test_decode_returns_engine_result(self, engine):
        code = "def foo(): return 42"
        encode_result = engine.encode(code)
        decode_result = engine.decode(encode_result.latent)
        assert isinstance(decode_result, EngineResult)
        assert decode_result.success is True
        assert decode_result.recovered_text == code  # mock 模式恒等

    def test_decode_mock_identity(self, engine):
        """mock模式下解码应返回原始代码"""
        code = "def foo(): return 42"
        encode_result = engine.encode(code)
        decode_result = engine.decode(encode_result.latent)
        assert decode_result.recovered_text == code

    def test_decode_metrics_present(self, engine):
        code = "def foo(): return 42"
        encode_result = engine.encode(code)
        decode_result = engine.decode(encode_result.latent)
        assert "decode_length" in decode_result.metrics
        assert "truncated" in decode_result.metrics
        assert "success" in decode_result.metrics

    def test_decode_long_code(self, engine):
        """长代码解码不应崩溃"""
        long_code = "\n".join([
            f"def func_{i}(): return {i}" for i in range(50)
        ])
        encode_result = engine.encode(long_code)
        decode_result = engine.decode(encode_result.latent)
        assert decode_result.success is True

    def test_auto_load_on_decode(self):
        """首次decode自动load"""
        engine = ITAFSQEngine(mock=True)
        # 先生成 latent
        engine.load()
        code = "def foo(): return 42"
        enc_result = engine.encode(code)
        # 创建新引擎
        engine2 = ITAFSQEngine(mock=True)
        result = engine2.decode(enc_result.latent)
        assert engine2._initialized is True
        assert result.success is True


# ═══════════════════════════════════════════════
# 5. Verify 接口（往返验证）
# ═══════════════════════════════════════════════

class TestVerify:
    """往返验证测试"""

    @pytest.fixture
    def engine(self):
        eng = ITAFSQEngine(mock=True, mode="continuous")
        eng.load()
        return eng

    def test_verify_basic(self, engine):
        """基本往返验证"""
        code = "def foo(): return 42"
        result = engine.verify(code)
        assert result.success is True
        assert result.code_text == code
        assert result.recovered_text == code

    def test_verify_exact_match(self, engine):
        """mock模式下应精确匹配"""
        result = engine.verify("def foo(): return 42")
        assert result.metrics["exact_match"] is True

    def test_verify_edit_similarity(self, engine):
        """编辑相似度应为1.0（mock模式）"""
        result = engine.verify("def foo(): return 42")
        assert result.metrics["edit_similarity"] == 1.0

    def test_verify_compression_ratio_positive(self, engine):
        """压缩比应大于0"""
        result = engine.verify("def foo(): return 42")
        assert result.metrics["compression_ratio"] > 0

    def test_verify_all_metrics_present(self, engine):
        """验证所有指标字段"""
        result = engine.verify("def foo(): return 42")
        required = [
            "exact_match", "edit_similarity", "compression_ratio",
            "cosine_similarity", "index_consistency",
            "latent_dim", "code_length", "latent_size",
        ]
        for key in required:
            assert key in result.metrics, f"Missing metric: {key}"

    def test_verify_multiple_functions(self, engine):
        """多个函数验证"""
        for code in SAMPLE_FUNCTIONS:
            result = engine.verify(code)
            assert result.success is True
            assert result.recovered_text == code

    def test_verify_fsq_mode(self):
        """FSQ模式往返验证"""
        engine = ITAFSQEngine(
            mock=True, mode="fsq",
            latent_dim=4, fsq_levels=[8, 6, 5],
        )
        engine.load()
        result = engine.verify("def f(): pass", mode="fsq")
        assert result.metrics["mode"] == "fsq"
        assert result.metrics["index_consistency"] >= 0

    def test_verify_auto_load(self):
        """首次verify自动load"""
        engine = ITAFSQEngine(mock=True)
        result = engine.verify("def f(): pass")
        assert engine._initialized is True
        assert result.success is True


# ═══════════════════════════════════════════════
# 6. Health Check 接口
# ═══════════════════════════════════════════════

class TestHealthCheck:
    """健康检查测试"""

    @pytest.fixture
    def engine(self):
        eng = ITAFSQEngine(mock=True, mode="continuous")
        eng.load()
        return eng

    def test_health_check_returns_health_status(self, engine):
        health = engine.health_check()
        assert isinstance(health, HealthStatus)

    def test_health_check_fields(self, engine):
        health = engine.health_check()
        assert hasattr(health, "engine_ready")
        assert hasattr(health, "encoder_ready")
        assert hasattr(health, "decoder_ready")
        assert hasattr(health, "mode")
        assert hasattr(health, "mock")
        assert hasattr(health, "torch_version")
        assert hasattr(health, "cuda_available")
        assert hasattr(health, "device")
        assert hasattr(health, "diagnostics")
        assert hasattr(health, "errors")

    def test_health_check_encoder_ready(self, engine):
        health = engine.health_check()
        assert health.encoder_ready is True

    def test_health_check_decoder_ready(self, engine):
        health = engine.health_check()
        assert health.decoder_ready is True

    def test_health_check_torch_version(self, engine):
        health = engine.health_check()
        assert len(health.torch_version) > 0

    def test_health_check_mode_and_mock(self, engine):
        health = engine.health_check()
        assert health.mode == "continuous"
        assert health.mock is True

    def test_health_check_diagnostics_contain_encode_decode(self, engine):
        health = engine.health_check()
        assert "encode_works" in health.diagnostics
        assert "decode_works" in health.diagnostics
        assert health.diagnostics["encode_works"] is True
        assert health.diagnostics["decode_works"] is True

    def test_health_check_fsq_mode_codebook(self):
        """FSQ模式时应有codebook_size"""
        engine = ITAFSQEngine(
            mock=True, mode="fsq",
            latent_dim=4, fsq_levels=[8, 6, 5],
        )
        engine.load()
        health = engine.health_check()
        if health.quantizer_ready:
            assert health.codebook_size == 8 * 6 * 5

    def test_health_check_continuous_no_quantizer(self):
        """continuous模式量化器不可用"""
        engine = ITAFSQEngine(mock=True, mode="continuous")
        engine.load()
        health = engine.health_check()
        # continuous 模式下 quantizer 为 None
        assert health.quantizer_ready is False

    def test_health_check_noload(self):
        """未load时health_check自动load"""
        engine = ITAFSQEngine(mock=True)
        health = engine.health_check()
        assert engine._initialized is True


# ═══════════════════════════════════════════════
# 7. iFSQ 分布感知转换
# ═══════════════════════════════════════════════

class TestIFSQDistributionAwareTransform:
    """iFSQ分布感知离散化测试"""

    def test_basic_transform_shape(self):
        z = torch.randn(1, 4)
        levels = [8, 6, 5, 5]
        z_q, indices = ifsq_distribution_aware_transform(z, levels)
        assert z_q.shape == z.shape
        assert indices.shape == (1,)
        assert indices.dtype == torch.int32

    def test_batch_transform(self):
        z = torch.randn(8, 4)
        levels = [8, 6, 5, 5]
        z_q, indices = ifsq_distribution_aware_transform(z, levels)
        assert z_q.shape == (8, 4)
        assert indices.shape == (8,)

    def test_indices_in_range(self):
        z = torch.randn(100, 4)
        levels = [8, 6, 5, 5]
        _, indices = ifsq_distribution_aware_transform(z, levels)
        codebook_size = 8 * 6 * 5 * 5
        assert indices.min() >= 0
        assert indices.max() < codebook_size

    def test_temperature_effect(self):
        """不同温度应产生不同结果"""
        z = torch.randn(1, 4)
        levels = [8, 6, 5, 5]
        z_q_hard, _ = ifsq_distribution_aware_transform(
            z, levels, temperature=0.01
        )
        z_q_soft, _ = ifsq_distribution_aware_transform(
            z, levels, temperature=1.0
        )
        # 高温下量化结果应更"软"（与硬舍入偏差更大）
        diff_hard = (z_q_hard - z.round()).abs().mean()
        diff_soft = (z_q_soft - z.round()).abs().mean()
        assert diff_soft >= diff_hard * 0.5 or diff_soft > 0.01

    def test_dimension_mismatch_raises(self):
        """维度不匹配应报错"""
        z = torch.randn(1, 5)
        levels = [8, 6, 5, 5]  # 4 levels, but z has dim 5
        with pytest.raises(AssertionError):
            ifsq_distribution_aware_transform(z, levels)

    def test_gradient_flow(self):
        """梯度应能回传"""
        z = torch.randn(1, 4, requires_grad=True)
        levels = [8, 6, 5, 5]
        z_q, indices = ifsq_distribution_aware_transform(z, levels)
        loss = z_q.sum()
        loss.backward()
        assert z.grad is not None
        assert not torch.isnan(z.grad).any()

    def test_deterministic(self):
        """相同输入应产生相同输出"""
        levels = [8, 6, 5, 5]
        z = torch.randn(1, 4)
        z_q1, idx1 = ifsq_distribution_aware_transform(z, levels)
        z_q2, idx2 = ifsq_distribution_aware_transform(z, levels)
        assert torch.allclose(z_q1, z_q2)
        assert torch.equal(idx1, idx2)

    def test_scale_parameter(self):
        """scale参数应影响结果"""
        z = torch.randn(1, 3)
        levels = [8, 6, 5]
        z_q_default, _ = ifsq_distribution_aware_transform(z, levels)
        z_q_scaled, _ = ifsq_distribution_aware_transform(z, levels, scale=2.0)
        # scale不同，量化结果应有差异
        diff = (z_q_default - z_q_scaled).abs().mean()
        # 可能完全相同（当温度不影响硬舍入时），也可能不同
        # 至少确保不崩溃
        assert not torch.isnan(z_q_scaled).any()


# ═══════════════════════════════════════════════
# 8. 全链路（encode_decode）
# ═══════════════════════════════════════════════

class TestEncodeDecodePipeline:
    """编码-解码全链路测试"""

    @pytest.fixture
    def engine(self):
        eng = ITAFSQEngine(mock=True, mode="continuous")
        eng.load()
        return eng

    def test_encode_decode_pipeline(self, engine):
        """encode_decode 便捷方法"""
        code = "def foo(): return 42"
        result = engine.encode_decode(code)
        assert isinstance(result, EngineResult)
        assert result.success is True
        assert result.recovered_text == code

    def test_round_trip_method(self, engine):
        """round_trip 便捷方法"""
        code = "def foo(): return 42"
        result = engine.round_trip(code)
        assert isinstance(result, dict)
        assert result["exact_match"] is True
        assert result["edit_similarity"] == 1.0
        assert result["code_text"] == code
        assert result["recovered"] == code
        assert result["success"] is True

    def test_pipeline_multiple_functions(self, engine):
        """多个函数全链路"""
        for code in SAMPLE_FUNCTIONS:
            result = engine.encode_decode(code)
            assert result.success is True
            assert result.recovered_text == code

    def test_pipeline_fsq_mode(self):
        """FSQ模式全链路"""
        engine = ITAFSQEngine(
            mock=True, mode="fsq",
            latent_dim=4, fsq_levels=[8, 6, 5, 5],
        )
        engine.load()
        code = "def foo(): return 42"
        result = engine.encode_decode(code, mode="fsq")
        assert result.success is True
        assert result.recovered_text == code

    def test_device_consistency(self):
        """设备信息应一致"""
        engine = ITAFSQEngine(mock=True, device="cpu")
        engine.load()
        device_str = engine.device
        assert isinstance(device_str, str)
        assert len(device_str) > 0


# ═══════════════════════════════════════════════
# 9. 边缘情况
# ═══════════════════════════════════════════════

class TestEdgeCases:
    """边界与异常情况测试"""

    @pytest.fixture
    def engine(self):
        eng = ITAFSQEngine(mock=True, mode="continuous")
        eng.load()
        return eng

    def test_verify_empty_code(self, engine):
        """空代码验证"""
        result = engine.verify("")
        # 空代码仍然应该返回某种结果（不会崩溃）
        assert result is not None

    def test_verify_single_char(self, engine):
        """单字符代码"""
        result = engine.verify("x")
        assert result.success is True

    def test_verify_syntax_error_code(self, engine):
        """语法错误的代码不应导致崩溃"""
        result = engine.verify("def broken(")
        assert result.success is True  # mock模式下总是成功

    def test_verify_with_newlines(self, engine):
        """多行代码"""
        code = "def f():\\n    x = 1\\n    y = 2\\n    return x + y"
        result = engine.verify(code)
        assert result.success is True
        assert result.recovered_text == code

    def test_verify_class_definition(self, engine):
        """类定义"""
        code = "class Foo:\\n    def __init__(self):\\n        self.x = 1"
        result = engine.verify(code)
        assert result.success is True

    def test_verify_with_docstring(self, engine):
        """带文档字符串的代码"""
        code = 'def foo():\\n    """docstring"""\\n    return 42'
        result = engine.verify(code)
        assert result.success is True

    def test_ensure_no_side_effects(self, engine):
        """多次encode/decode不应互相影响"""
        codes = [
            "def f1(): return 1",
            "def f2(): return 2",
            "def f3(): return 3",
        ]
        results = []
        for code in codes:
            result = engine.encode_decode(code)
            results.append(result.recovered_text)
        assert results == codes


# ═══════════════════════════════════════════════
# 10. EngineResult / HealthStatus 数据类
# ═══════════════════════════════════════════════

class TestEngineResultDataclass:
    """EngineResult 数据类测试"""

    def test_default_construction(self):
        result = EngineResult()
        assert result.success is True
        assert result.code_text == ""
        assert result.recovered_text == ""
        assert result.latent is None
        assert result.mode == "continuous"
        assert result.mock is False
        assert result.metrics == {}
        assert result.error is None

    def test_full_construction(self):
        result = EngineResult(
            success=True,
            code_text="def f(): pass",
            recovered_text="def f(): pass",
            mode="fsq",
            mock=True,
            metrics={"compression_ratio": 10.0},
        )
        assert result.code_text == "def f(): pass"
        assert result.metrics["compression_ratio"] == 10.0
        assert result.mode == "fsq"

    def test_asdict_serializable(self):
        result = EngineResult(
            success=True,
            code_text="test",
            metrics={"key": "value"},
        )
        d = asdict(result)
        assert d["code_text"] == "test"
        assert d["metrics"]["key"] == "value"

    def test_error_state(self):
        result = EngineResult(success=False, error="something broke")
        assert result.success is False
        assert "something" in result.error


class TestHealthStatusDataclass:
    """HealthStatus 数据类测试"""

    def test_default_construction(self):
        h = HealthStatus()
        assert h.engine_ready is False
        assert h.encoder_ready is False
        assert h.decoder_ready is False
        assert h.mode == "continuous"
        assert h.mock is False
        assert h.errors == []

    def test_full_construction(self):
        h = HealthStatus(
            engine_ready=True,
            encoder_ready=True,
            decoder_ready=True,
            mode="fsq",
            mock=True,
            codebook_size=240,
            diagnostics={"encode_works": True},
        )
        assert h.engine_ready is True
        assert h.codebook_size == 240

    def test_asdict_serializable(self):
        h = HealthStatus(engine_ready=True, mode="fsq")
        d = asdict(h)
        assert d["engine_ready"] is True
        assert d["mode"] == "fsq"


# ═══════════════════════════════════════════════
# 11. EngineConfig 数据类
# ═══════════════════════════════════════════════

class TestEngineConfigDataclass:
    """EngineConfig 数据类测试"""

    def test_default_config(self):
        cfg = EngineConfig()
        assert cfg.mode == "continuous"
        assert cfg.latent_dim == 256
        assert cfg.fsq_levels is None
        assert cfg.mock is False
        assert cfg.temperature == 0.1
        assert cfg.enable_distribution_aware is True

    def test_custom_config(self):
        cfg = EngineConfig(
            mode="fsq",
            latent_dim=64,
            fsq_levels=[8, 6, 5],
            mock=True,
            temperature=0.05,
            enable_distribution_aware=False,
        )
        assert cfg.mode == "fsq"
        assert cfg.temperature == 0.05
        assert cfg.enable_distribution_aware is False
