"""Decoder 单元测试"""

import pytest
import torch


class TestPythonTokenizer:
    """测试 PythonTokenizer"""

    def test_encode_decode_roundtrip(self):
        """编码→解码往返一致性（特殊标记被跳过）"""
        from src.decoder import PythonTokenizer

        tokenizer = PythonTokenizer()
        code = "def factorial(n: int) -> int:\n    if n <= 1:\n        return 1"
        tokens = tokenizer.encode(code)
        decoded = tokenizer.decode(tokens)
        # 标识符变x，字面量变0，但结构保留
        assert "def" in decoded
        assert "if" in decoded
        assert "return" in decoded

    def test_encode_keywords(self):
        """关键字被正确编码"""
        from src.decoder import PythonTokenizer, PYTHON_KEYWORDS

        tokenizer = PythonTokenizer()
        for kw in ["def", "if", "else", "return", "for", "while", "class", "import"]:
            assert kw in tokenizer.token_to_id, f"关键字 {kw} 不在词表中"

    def test_encode_operators(self):
        """运算符被正确编码"""
        from src.decoder import PythonTokenizer

        tokenizer = PythonTokenizer()
        for op in ["+", "-", "*", "/", "=", "==", "!=", "<", ">", "->"]:
            assert op in tokenizer.token_to_id, f"运算符 {op} 不在词表中"

    def test_encode_empty_string(self):
        """空字符串编码"""
        from src.decoder import PythonTokenizer

        tokenizer = PythonTokenizer()
        tokens = tokenizer.encode("")
        assert len(tokens) >= 2  # <bos> + <eos>
        assert tokens[0] == 1  # <bos>
        assert tokens[-1] == 2  # <eos>

    def test_encode_complex_code(self):
        """复杂代码编码不崩溃"""
        from src.decoder import PythonTokenizer

        tokenizer = PythonTokenizer()
        code = """
from typing import List, Dict, Optional

class DataProcessor:
    def process(self, items: List[Dict]) -> List[str]:
        \"\"\"Process items\"\"\"
        results = []
        for item in items:
            if item.get("valid", False):
                results.append(item["name"])
        return results
"""
        tokens = tokenizer.encode(code)
        assert len(tokens) > 10
        assert 1 in tokens  # <bos>
        assert 2 in tokens  # <eos>

    def test_decode_skip_special(self):
        """解码时跳过特殊标记（<nl>变成换行）"""
        from src.decoder import PythonTokenizer

        tokenizer = PythonTokenizer()
        # 构造token序列：<bos> def <nl> <eos>
        tokens = [
            tokenizer.token_to_id["<bos>"],
            tokenizer.token_to_id["def"],
            tokenizer.token_to_id["<nl>"],
            tokenizer.token_to_id["<eos>"],
        ]
        result = tokenizer.decode(tokens)
        assert "\n" in result  # <nl> 变成换行
        assert "def" in result

    def test_decode_keep_special(self):
        """skip_special=False时保留特殊标记"""
        from src.decoder import PythonTokenizer

        tokenizer = PythonTokenizer()
        tokens = [
            tokenizer.token_to_id["<bos>"],
            tokenizer.token_to_id["def"],
            tokenizer.token_to_id["<eos>"],
        ]
        result = tokenizer.decode(tokens, skip_special=False)
        assert "<bos>" in result
        assert "<eos>" in result

    def test_vocab_size_property(self):
        """vocab_size 返回正确值"""
        from src.decoder import PythonTokenizer

        tokenizer = PythonTokenizer(max_vocab_size=2048)
        assert tokenizer.vocab_size <= 2048
        assert tokenizer.vocab_size > 100  # 至少包含关键字+运算符


class TestCodeDecoder:
    """测试 CodeDecoder（Transformer解码器）"""

    def test_init(self):
        """解码器初始化成功"""
        from src.decoder import CodeDecoder

        decoder = CodeDecoder(vocab_size=256, d_model=64, nhead=2, num_layers=1)
        assert decoder.d_model == 64

    def test_forward_shape(self):
        """前向传播输出形状正确"""
        from src.decoder import CodeDecoder

        decoder = CodeDecoder(vocab_size=256, d_model=64, nhead=2, num_layers=1)
        decoder.eval()

        batch, mem_len, tgt_len = 2, 16, 10
        memory = torch.randn(batch, mem_len, 64)
        tgt = torch.randint(1, 256, (batch, tgt_len))

        with torch.no_grad():
            logits = decoder(memory, tgt)

        assert logits.shape == (batch, tgt_len, 256)

    def test_generate_shape(self):
        """自回归生成产生正确形状的输出"""
        from src.decoder import CodeDecoder

        decoder = CodeDecoder(vocab_size=256, d_model=64, nhead=2, num_layers=1)
        decoder.eval()

        memory = torch.randn(1, 16, 64)
        with torch.no_grad():
            tokens = decoder.generate(memory, max_len=20)

        assert tokens.dim() == 2
        assert tokens.size(0) == 1  # batch=1
        assert tokens.size(1) <= 20

    def test_generate_starts_with_bos(self):
        """生成序列以<bos>开头（ID=1）"""
        from src.decoder import CodeDecoder

        decoder = CodeDecoder(vocab_size=256, d_model=64, nhead=2, num_layers=1)
        decoder.eval()

        memory = torch.randn(1, 16, 64)
        with torch.no_grad():
            tokens = decoder.generate(memory, max_len=20)

        assert tokens[0, 0].item() == 1  # <bos>

    def test_loss_decreases(self):
        """经过一步训练后loss下降"""
        from src.decoder import CodeDecoder
        import torch.nn.functional as F

        decoder = CodeDecoder(vocab_size=256, d_model=64, nhead=2, num_layers=1)
        decoder.train()
        optimizer = torch.optim.Adam(decoder.parameters(), lr=0.01)

        batch, mem_len, tgt_len = 2, 16, 10
        memory = torch.randn(batch, mem_len, 64)
        tgt = torch.randint(1, 255, (batch, tgt_len + 1))

        # Step 1: 计算初始loss
        tgt_input = tgt[:, :-1]
        tgt_labels = tgt[:, 1:]
        logits_before = decoder(memory, tgt_input)
        loss_before = F.cross_entropy(
            logits_before.reshape(-1, 256),
            tgt_labels.reshape(-1),
            ignore_index=0,
        )

        # 训练10步
        for _ in range(10):
            optimizer.zero_grad()
            logits = decoder(memory, tgt_input)
            loss = F.cross_entropy(
                logits.reshape(-1, 256),
                tgt_labels.reshape(-1),
                ignore_index=0,
            )
            loss.backward()
            optimizer.step()

        # Step 2: 检查loss是否下降
        logits_after = decoder(memory, tgt_input)
        loss_after = F.cross_entropy(
            logits_after.reshape(-1, 256),
            tgt_labels.reshape(-1),
            ignore_index=0,
        )

        assert loss_after < loss_before, f"Loss 未下降: {loss_after:.4f} >= {loss_before:.4f}"


class TestITADecoder:
    """测试 ITADecoder（高级封装）"""

    def test_init_mock(self):
        """Mock模式初始化"""
        from src.decoder import ITADecoder

        decoder = ITADecoder(mock=True)
        assert decoder.mock is True
        assert decoder.is_trained is False

    def test_init_real(self):
        """真实模式初始化"""
        from src.decoder import ITADecoder

        decoder = ITADecoder(mock=False, device="cpu")
        assert decoder.mock is False
        assert decoder.tokenizer is not None
        assert decoder.decoder is not None

    def test_decode_latent_mock(self):
        """Mock模式下的decode_latent返回原始代码"""
        from src.decoder import ITADecoder

        decoder = ITADecoder(mock=True)

        code = "def foo(): pass"

        class MockLatent:
            code_text = code
            continuous = None
            indices = None
            codes = None
            latent_dim = 256
            mode = "continuous"
            compression_ratio = 0.0
            mock_mode = True
            metadata = {}

        result, metrics = decoder.decode_latent(MockLatent())
        assert result == code
        assert metrics["mock"] is True

    def test_decode_latent_untrained(self):
        """未训练的解码器应返回原始代码并标记untrained"""
        from src.decoder import ITADecoder

        decoder = ITADecoder(mock=False, device="cpu")

        code = "def foo(): pass"

        class MockLatent:
            code_text = code
            continuous = torch.randn(1, 1, 256)
            indices = None
            codes = None
            latent_dim = 256
            mode = "continuous"
            compression_ratio = 0.0
            mock_mode = True
            metadata = {}

        result, metrics = decoder.decode_latent(MockLatent())
        assert result == code
        assert metrics["untrained"] is True

    def test_decode_latent_no_latent(self):
        """无隐向量时优雅降级"""
        from src.decoder import ITADecoder

        decoder = ITADecoder(mock=True)

        class EmptyLatent:
            code_text = ""
            continuous = None
            indices = None
            codes = None
            latent_dim = 256
            mode = "continuous"
            compression_ratio = 0.0
            mock_mode = True
            metadata = {}

        result, metrics = decoder.decode_latent(EmptyLatent())
        assert metrics["success"] is True  # mock模式总是成功


class TestEncoderIntegration:
    """测试 encoder.py 与 decoder.py 的集成"""

    def test_encoder_has_decoder(self):
        """ITAEncoder初始化时创建ITADecoder"""
        from src.encoder import ITAEncoder

        encoder = ITAEncoder(mock=True, mode="continuous")
        assert hasattr(encoder, "decoder")
        assert encoder.decoder.mock is True

    def test_encode_decode_mock(self):
        """Mock模式下编码→解码往返一致"""
        from src.encoder import ITAEncoder

        encoder = ITAEncoder(mock=True, mode="continuous")
        code = "def add(a, b): return a + b"

        latent = encoder.encode(code)
        recovered = encoder.decode(latent)

        assert recovered == code, f"Mock decode failed: {recovered} != {code}"

    def test_round_trip_has_mock_mode(self):
        """round_trip标记mock_mode（军规一）"""
        from src.encoder import ITAEncoder

        encoder = ITAEncoder(mock=True, mode="continuous")
        code = "def add(a, b): return a + b"

        result = encoder.round_trip(code)
        assert "mock_mode" in result
        assert result["mock_mode"] is True

    def test_encode_with_decoder_non_mock(self):
        """非mock模式下编码和解码使用真实解码器"""
        from src.encoder import ITAEncoder

        encoder = ITAEncoder(mock=False, mode="continuous")
        code = "def foo(): pass"

        latent = encoder.encode(code)
        # 非mock模式下decoder.decode_latent应该调用，但因为未训练会返回untrained
        import logging
        logging.getLogger().setLevel(logging.ERROR)  # 抑制warning

        recovered = encoder.decode(latent)
        assert recovered is not None
        # 因为decoder未训练，应返回原始代码
        assert recovered == code
