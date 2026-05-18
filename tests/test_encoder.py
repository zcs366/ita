"""Tests for ITA Encoder module

Tests HiddenStateExtractor, ProjectionLayer, FSQQuantizer, ITAEncoder
in mock mode (no model weights required).
"""

from dataclasses import asdict

import pytest
import torch

from src.encoder import (
    HiddenStateExtractor,
    ProjectionLayer,
    FSQQuantizer,
    ITAEncoder,
    LatentCode,
)


# ═══════════════════════════════════════════════
# HiddenStateExtractor
# ═══════════════════════════════════════════════

class TestHiddenStateExtractor:
    """隐状态提取器测试"""

    def test_mock_initialization(self):
        ext = HiddenStateExtractor(mock=True)
        assert ext.mock is True
        assert ext._loaded is False
        assert ext.hidden_dim == 896  # Qwen2.5-Coder-0.5B

    def test_mock_extract_returns_tensor(self):
        ext = HiddenStateExtractor(mock=True)
        code = "def foo(): return 42"
        h = ext(code)
        assert isinstance(h, torch.Tensor)
        assert h.shape == (1, 896)
        assert h.dtype == torch.float32

    def test_mock_extract_deterministic(self):
        """相同代码应产生相同向量"""
        ext = HiddenStateExtractor(mock=True)
        code = "def foo(): return 42"
        h1 = ext(code)
        h2 = ext(code)
        assert torch.allclose(h1, h2)

    def test_mock_extract_different_code_different_vector(self):
        """不同代码应产生不同向量"""
        ext = HiddenStateExtractor(mock=True)
        h1 = ext("def foo(): return 1")
        h2 = ext("def bar(): return 2")
        assert not torch.allclose(h1, h2)

    def test_mock_extract_empty_code(self):
        """空代码也应产生向量"""
        ext = HiddenStateExtractor(mock=True)
        h = ext("")
        assert h.shape == (1, 896)
        assert not torch.isnan(h).any()

    def test_mock_extract_long_code(self):
        """长代码不应崩溃"""
        ext = HiddenStateExtractor(mock=True)
        long_code = "\n".join([f"x{i} = {i}" for i in range(100)])
        h = ext(long_code)
        assert h.shape == (1, 896)

    def test_model_name_mapping(self):
        ext = HiddenStateExtractor(
            model_name="Qwen/Qwen2.5-Coder-1.5B-Instruct", mock=True)
        assert ext.hidden_dim == 1536

    def test_device_detection(self):
        ext = HiddenStateExtractor(mock=True, device="cpu")
        assert ext.device == "cpu"

    def test_load_mock_does_nothing(self):
        ext = HiddenStateExtractor(mock=True)
        ext.load()
        assert ext._loaded is True

    def test_repr(self):
        ext = HiddenStateExtractor(mock=True)
        r = repr(ext)
        assert "HiddenStateExtractor" in r
        assert "mock=True" in r


# ═══════════════════════════════════════════════
# ProjectionLayer
# ═══════════════════════════════════════════════

class TestProjectionLayer:
    """投影层测试"""

    def test_projection_shape(self):
        proj = ProjectionLayer(hidden_dim=1536, latent_dim=256, device="cpu")
        x = torch.randn(1, 1536)
        z = proj(x)
        assert z.shape == (1, 256)

    def test_inverse_shape(self):
        proj = ProjectionLayer(hidden_dim=1536, latent_dim=256, device="cpu")
        z = torch.randn(1, 256)
        h = proj.inverse_forward(z)
        assert h.shape == (1, 1536)

    def test_projection_different_batch_sizes(self):
        proj = ProjectionLayer(hidden_dim=512, latent_dim=128, device="cpu")
        for batch in [1, 4, 16]:
            x = torch.randn(batch, 512)
            z = proj(x)
            assert z.shape == (batch, 128)

    def test_projection_gradient_flows(self):
        proj = ProjectionLayer(hidden_dim=128, latent_dim=64, device="cpu")
        x = torch.randn(1, 128, requires_grad=True)
        z = proj(x)
        loss = z.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_inverse_gradient_flows(self):
        proj = ProjectionLayer(hidden_dim=128, latent_dim=64, device="cpu")
        z = torch.randn(1, 64, requires_grad=True)
        h = proj.inverse_forward(z)
        loss = h.sum()
        loss.backward()
        assert z.grad is not None

    def test_repr(self):
        proj = ProjectionLayer(hidden_dim=896, latent_dim=256, device="cpu")
        r = repr(proj)
        assert "ProjectionLayer" in r
        assert "896→256" in r


# ═══════════════════════════════════════════════
# FSQQuantizer
# ═══════════════════════════════════════════════

class TestFSQQuantizer:
    """FSQ量化器测试"""

    def test_initialization(self):
        quant = FSQQuantizer(levels=[8, 6, 5, 5], latent_dim=4)
        assert quant.codebook_size == 8 * 6 * 5 * 5
        assert quant.latent_dim == 4

    def test_quantize_2d_input(self):
        """2D输入 (batch, dim) 应自动适配"""
        quant = FSQQuantizer(levels=[8, 6, 5], latent_dim=3)
        z = torch.randn(4, 3)
        z_q, indices = quant(z)
        assert z_q.shape == (4, 1, 3)  # unsqueezed to 3D
        assert indices.shape == (4, 1)
        assert indices.dtype == torch.int32

    def test_quantize_3d_input(self):
        """3D输入 (batch, seq, dim) 直达"""
        quant = FSQQuantizer(levels=[8, 6, 5], latent_dim=3)
        z = torch.randn(4, 1, 3)
        z_q, indices = quant(z)
        assert z_q.shape == (4, 1, 3)
        assert indices.shape == (4, 1)

    def test_encode_decode_roundtrip(self):
        """索引→码字→重建应在量化误差内可逆"""
        quant = FSQQuantizer(levels=[8, 6, 5], latent_dim=3)
        z = torch.randn(1, 3)
        indices = quant.encode_to_indices(z)
        z_recovered = quant.decode_from_indices(indices)
        assert z_recovered.shape == (1, 3)
        # 量化后信息有损失，但形状应一致
        assert not torch.isnan(z_recovered).any()

    def test_codebook_size_computed_correctly(self):
        quant = FSQQuantizer(levels=[8, 5, 5, 5], latent_dim=4)
        assert quant.codebook_size == 1000  # 8*5*5*5

    def test_quantizer_repr(self):
        quant = FSQQuantizer(levels=[8, 6, 5], latent_dim=3)
        r = repr(quant)
        assert "FSQQuantizer" in r
        assert "codebook=" in r


# ═══════════════════════════════════════════════
# ITAEncoder (主类)
# ═══════════════════════════════════════════════

SAMPLE_FUNCTIONS = [
    "def add(a, b): return a + b",
    "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)",
    "def hello(): print('hello world')",
]

class TestITAEncoder:
    """ITA编码器主类测试（mock模式）"""

    @pytest.fixture
    def encoder(self):
        return ITAEncoder(mock=True, mode="continuous")

    def test_initialization(self, encoder):
        assert encoder.mock is True
        assert encoder.mode == "continuous"
        assert encoder.latent_dim == 256
        assert encoder.extractor is not None
        assert encoder.projection is not None
        assert encoder.quantizer is None  # continuous mode

    def test_init_fsq_mode(self):
        """FSQ模式应初始化量化器"""
        encoder = ITAEncoder(mock=True, mode="fsq")
        assert encoder.quantizer is not None
        assert encoder.mode == "fsq"

    def test_init_dual_mode(self):
        """双模式应初始化量化器"""
        encoder = ITAEncoder(mock=True, mode="dual")
        assert encoder.quantizer is not None

    def test_encode_returns_latent_code(self, encoder):
        code = "def foo(): return 42"
        latent = encoder.encode(code)
        assert isinstance(latent, LatentCode)
        assert latent.code_text == code
        assert latent.continuous is not None
        assert latent.continuous.shape == (1, 256)
        assert latent.mode == "continuous"
        assert latent.compression_ratio > 0

    def test_encode_fsq_mode(self):
        encoder = ITAEncoder(mock=True, mode="fsq",
                             latent_dim=4,
                             fsq_levels=[8, 6, 5])
        code = "def foo(): return 42"
        latent = encoder.encode(code, mode="fsq")
        assert latent.indices is not None
        assert latent.codes is not None

    def test_decode_returns_code(self, encoder):
        code = "def foo(): return 42"
        latent = encoder.encode(code)
        recovered = encoder.decode(latent)
        assert isinstance(recovered, str)
        # mock模式下解码返回原始代码
        assert recovered == code

    def test_round_trip_basic(self, encoder):
        code = "def foo(): return 42"
        result = encoder.round_trip(code)
        assert result["exact_match"] is True
        assert result["edit_similarity"] == 1.0
        assert result["compression_ratio"] > 0
        assert result["code_text"] == code
        assert result["recovered"] == code

    def test_round_trip_all_metrics_present(self, encoder):
        result = encoder.round_trip("def f(): pass")
        required_keys = [
            "exact_match", "edit_similarity", "compression_ratio",
            "cosine_similarity", "index_consistency",
            "latent_dim", "mode", "code_length", "latent_size"
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_round_trip_multiple_functions(self, encoder):
        for code in SAMPLE_FUNCTIONS:
            result = encoder.round_trip(code)
            assert result["exact_match"] is True
            assert result["latent_dim"] == 256

    def test_round_trip_fsq_mode(self):
        encoder = ITAEncoder(mock=True, mode="fsq",
                             latent_dim=4,
                             fsq_levels=[8, 6, 5])
        code = "def foo(): return 42"
        result = encoder.round_trip(code, mode="fsq")
        assert result["mode"] == "fsq"
        # FSQ模式下index_consistency应≥0（不离谱）
        assert 0 <= result["index_consistency"] <= 1.0

    def test_encode_with_different_latent_dims(self):
        for dim in [32, 64, 128, 256]:
            encoder = ITAEncoder(mock=True, mode="continuous",
                                 latent_dim=dim)
            code = "def f(): pass"
            latent = encoder.encode(code)
            assert latent.continuous.shape == (1, dim), \
                f"Expected (1, {dim}), got {latent.continuous.shape}"

    def test_load_does_not_crash(self, encoder):
        encoder.load()

    def test_repr(self, encoder):
        r = repr(encoder)
        assert "ITAEncoder" in r

    def test_encode_long_function(self, encoder):
        long_code = "\n".join([
            f"def func_{i}(): return {i}" for i in range(50)
        ])
        latent = encoder.encode(long_code)
        assert latent.continuous.shape == (1, 256)
        assert not torch.isnan(latent.continuous).any()

    def test_encode_empty_string(self, encoder):
        """空字符串不应崩溃"""
        latent = encoder.encode("")
        assert latent.continuous is not None

    def test_code_length_in_result(self, encoder):
        code = "def f(): return 42"
        result = encoder.round_trip(code)
        assert result["code_length"] == len(code)

    def test_latent_size_correct(self, encoder):
        code = "def f(): return 42"
        result = encoder.round_trip(code)
        # continuous mode: latent_size = 256 floats
        assert result["latent_size"] == 256

    def test_encode_default_mode_matches_init(self, encoder):
        """不传mode时使用初始化时的mode"""
        code = "def f(): return 42"
        latent = encoder.encode(code)
        assert latent.mode == encoder.mode

    def test_encode_override_mode(self):
        """dual模式可切换输出格式"""
        encoder = ITAEncoder(mock=True, mode="dual",
                             latent_dim=4, fsq_levels=[8, 6, 5])
        code = "def f(): return 42"
        latent = encoder.encode(code, mode="fsq")
        assert latent.mode == "fsq"
        assert latent.indices is not None
        # 再切回continuous
        latent2 = encoder.encode(code, mode="continuous")
        assert latent2.mode == "continuous"
        assert latent2.indices is None
        assert latent2.continuous is not None

    def test_latent_compression_ratio_grows_with_code(self, encoder):
        """长代码应有更高压缩比"""
        short = encoder.encode("def f(): return 1")
        long = encoder.encode("def f():\n    " + "\n    ".join(
            [f"x{i} = {i}" for i in range(50)]))
        # 长代码的压缩比应更大（代码更长但latent_size相同）
        assert long.compression_ratio > short.compression_ratio

    def test_eval_core_set(self, encoder):
        from src.dataset import CodeFunctionDataset
        dataset = CodeFunctionDataset()
        demos = dataset.load_demo_functions()
        results = encoder.eval_core_set(demos)
        assert len(results) == 4  # 4 demo functions
        for r in results:
            assert "func_name" in r
            assert "complexity" in r
            assert r["exact_match"] is True  # mock模式


# ═══════════════════════════════════════════════
# LatentCode DataClass
# ═══════════════════════════════════════════════

class TestLatentCode:
    def test_default_construction(self):
        lc = LatentCode(code_text="def f(): pass")
        assert lc.code_text == "def f(): pass"
        assert lc.continuous is None
        assert lc.indices is None
        assert lc.latent_dim == 256
        assert lc.mode == "continuous"
        assert lc.compression_ratio == 0.0

    def test_full_construction(self):
        lc = LatentCode(
            code_text="test",
            continuous=torch.randn(1, 256),
            indices=torch.tensor([42]),
            latent_dim=256,
            mode="fsq",
            compression_ratio=10.5,
        )
        assert lc.mode == "fsq"
        assert lc.compression_ratio == 10.5

    def test_asdict_serializable(self):
        lc = LatentCode(code_text="test", compression_ratio=3.0)
        d = asdict(lc)
        assert d["code_text"] == "test"
        assert d["compression_ratio"] == 3.0
        assert d["latent_dim"] == 256
