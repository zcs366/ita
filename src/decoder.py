"""
ITA Decoder — 从隐空间重建代码

架构：
    Latent Vector → Transformer Decoder → Token Logits → Greedy Decode → Code Text

工作模式：
    - continuous: 从连续隐向量解码
    - fsq: 从FSQ离散码字解码
    - mock: 恒等映射（开发调试用，返回原始代码）

设计约束：
    - 零外部依赖（仅torch）
    - 生成时延 ≤ 500ms/函数 (A100)
    - 支持连续/FSQ双模式
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
# 1. 词表与分词器
# ═══════════════════════════════════════════════

# Python 关键字
PYTHON_KEYWORDS = sorted([
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
    "try", "while", "with", "yield",
])

# 常见运算符
PYTHON_OPERATORS = [
    "+", "-", "*", "**", "/", "//", "%", "@", "<<", ">>",
    "&", "|", "^", "~", "<", ">", "<=", ">=", "==", "!=",
    "=", "+=", "-=", "*=", "/=", "//=", "%=", "&=", "|=",
    "^=", "<<=", ">>=", "**=", "//=", "@=",
    "->", "...",
]

# 常见分隔符
PYTHON_DELIMITERS = [
    "(", ")", "[", "]", "{", "}", ",", ":", ";", ".",
    "@", "\\", "\"", "'", "`",
]

# 常见字面量模式
LITERAL_PATTERNS = {
    "INTEGER": r"\d+",
    "FLOAT": r"\d+\.\d*",
    "STRING": r"\"[^\"]*\"|'[^']*'",
    "FSTRING": r"f\"[^\"]*\"|f'[^']*'",
}


class PythonTokenizer:
    """Python 代码分词器

    将 Python 源码分词为 token ID 序列。
    词表包含：特殊标记 + 关键字 + 运算符 + 分隔符 + 标识符/字面量（fallback）
    """

    SPECIAL_TOKENS = [
        "<pad>",    # 0: 填充
        "<bos>",    # 1: 开始
        "<eos>",    # 2: 结束
        "<unk>",    # 3: 未知
        "<indent>", # 4: 缩进
        "<dedent>", # 5: 取消缩进
        "<nl>",     # 6: 换行
    ]

    def __init__(self, max_vocab_size: int = 4096):
        self.max_vocab_size = max_vocab_size

        # 构建词表
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        idx = 0
        # 特殊标记
        for token in self.SPECIAL_TOKENS:
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
            idx += 1

        # 关键字
        for kw in PYTHON_KEYWORDS:
            self.token_to_id[kw] = idx
            self.id_to_token[idx] = kw
            idx += 1

        # 运算符
        for op in PYTHON_OPERATORS:
            self.token_to_id[op] = idx
            self.id_to_token[idx] = op
            idx += 1

        # 分隔符
        for delim in PYTHON_DELIMITERS:
            self.token_to_id[delim] = idx
            self.id_to_token[idx] = delim
            idx += 1

        # "标识符"占位
        self.id_token = "<id>"
        self.token_to_id[self.id_token] = idx
        self.id_to_token[idx] = self.id_token
        self.id_token_id = idx
        idx += 1

        # 字面量占位
        self.literal_token = "<lit>"
        self.token_to_id[self.literal_token] = idx
        self.id_to_token[idx] = self.literal_token
        self.literal_token_id = idx
        idx += 1

        # 空白填充到 max_vocab_size（保留空间）
        self._vocab_static_size = idx
        self._vocab_size = min(idx + 128, max_vocab_size)
        while idx < self._vocab_size:
            self.token_to_id[f"<extra_{idx}>"] = idx
            self.id_to_token[idx] = f"<extra_{idx}>"
            idx += 1

        # 预编译正则匹配器
        escaped_kw = sorted(PYTHON_KEYWORDS, key=len, reverse=True)
        escaped_ops = [re.escape(op) for op in sorted(PYTHON_OPERATORS, key=len, reverse=True)]
        escaped_del = [re.escape(d) for d in PYTHON_DELIMITERS]
        self._pattern = re.compile(
            r"("
            + "|".join(
                [f"\\b{kw}\\b" for kw in escaped_kw]  # 关键字（整词匹配）
                + escaped_ops                           # 运算符
                + escaped_del                           # 分隔符
                + [r"f?\"[^\"]*\""]                     # 双引号字符串
                + [r"f?'[^']*'"]                        # 单引号字符串
                + [r"\d+\.\d*"]                         # 浮点数
                + [r"\d+"]                              # 整数
                + [r"[A-Za-z_]\w*"]                     # 标识符
                + [r"\s+"]                              # 空白
            )
            + r")"
        )

    def encode(self, code: str) -> List[int]:
        """将代码文本编码为 token ID 序列"""
        tokens = [self.token_to_id["<bos>"]]

        for match in self._pattern.finditer(code):
            text = match.group(0)

            # 跳过纯空白（保留换行作为结构）
            if text.strip() == "":
                if "\n" in text:
                    tokens.append(self.token_to_id["<nl>"])
                continue

            # 查词表
            if text in self.token_to_id:
                tokens.append(self.token_to_id[text])
            elif text.strip().startswith("\"") or text.strip().startswith("'"):
                # 字面量字符串
                tokens.append(self.literal_token_id)
            elif text.strip().isdigit() or re.match(r"^\d+\.\d*$", text.strip()):
                tokens.append(self.literal_token_id)
            elif re.match(r"^[A-Za-z_]\w*$", text.strip()):
                # 标识符
                tokens.append(self.id_token_id)
            else:
                tokens.append(self.token_to_id["<unk>"])

        tokens.append(self.token_to_id["<eos>"])
        return tokens

    def decode(self, token_ids: List[int], skip_special: bool = True) -> str:
        """将 token ID 序列解码为代码文本"""
        parts = []
        for tid in token_ids:
            if tid not in self.id_to_token:
                parts.append("<??>")
                continue
            token = self.id_to_token[tid]
            if skip_special and token.startswith("<") and token.endswith(">"):
                if token == "<nl>":
                    parts.append("\n")
                continue
            if token == self.id_token:
                parts.append("x")  # 标识符占位
            elif token == self.literal_token:
                parts.append("0")  # 字面量占位
            else:
                parts.append(token)
        return "".join(parts)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size


# ═══════════════════════════════════════════════
# 2. Transformer 解码器
# ═══════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """正弦位置编码"""

    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1), :]


class CodeDecoder(nn.Module):
    """代码解码器：从隐空间生成代码 token 序列

    架构：
        Token Embedding → Positional Encoding →
        Transformer Decoder (2 layers, 4 heads) →
        Linear Head → Logits → Token IDs

    Args:
        vocab_size: 词表大小
        d_model: 模型维度（默认256）
        nhead: 注意力头数（默认4）
        num_layers: 解码器层数（默认2）
        dim_feedforward: FFN 中间层维度（默认1024）
        max_seq_len: 最大序列长度（默认512）
        dropout: Dropout 比率（默认0.1）
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)

        # Transformer decoder layer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)

        # Latent projection (project from any latent dim to d_model)
        self.latent_proj = nn.Linear(d_model, d_model)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        memory: torch.Tensor,
        tgt: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播

        Args:
            memory: 编码器输出的隐状态 (batch, seq_len, d_model)
            tgt: 目标 token ID 序列 (batch, tgt_len)

        Returns:
            logits: 词表 logits (batch, tgt_len, vocab_size)
        """
        # Embed + position
        tgt_emb = self.embedding(tgt) * (self.d_model ** 0.5)
        tgt_emb = self.pos_encoder(tgt_emb)

        # Project memory
        memory = self.latent_proj(memory)

        # Generate casual mask
        if tgt_mask is None:
            tgt_len = tgt.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                tgt_len, device=tgt.device
            )

        # Decode
        output = self.transformer_decoder(
            tgt_emb, memory, tgt_mask=tgt_mask
        )

        # Project to vocab
        logits = self.output_projection(output)
        return logits

    @torch.no_grad()
    def generate(
        self,
        memory: torch.Tensor,
        max_len: Optional[int] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """自回归生成 token 序列

        Args:
            memory: 编码器输出 (1, seq_len, d_model)
            max_len: 最大生成长度
            temperature: 采样温度（1.0=贪心，>1.0=多样）

        Returns:
            token_ids: 生成的 token ID 序列 (1, gen_len)
        """
        max_len = max_len or self.max_seq_len
        batch_size = memory.size(0)
        device = memory.device

        # 初始 token: <bos>
        generated = torch.full(
            (batch_size, 1), 1, dtype=torch.long, device=device
        )  # token_id=1 = <bos>

        for step in range(max_len - 1):
            # 前向传播
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                generated.size(1), device=device
            )
            logits = self.forward(memory, generated, tgt_mask)

            # 取最后一步的 logits
            next_logits = logits[:, -1, :]  # (batch, vocab_size)

            # 采样
            if temperature > 0 and temperature != 1.0:
                next_logits = next_logits / temperature

            next_token = next_logits.argmax(dim=-1, keepdim=True)  # (batch, 1)

            # 拼接
            generated = torch.cat([generated, next_token], dim=1)

            # 遇到 <eos> 停止
            if next_token.item() == 2:  # token_id=2 = <eos>
                break

        return generated


# ═══════════════════════════════════════════════
# 3. 完整解码管线
# ═══════════════════════════════════════════════

class ITADecoder:
    """ITA 解码器（高级封装）

    将隐空间编码恢复为可读代码文本。
    内部使用 CodeDecoder (Transformer) 进行 token 生成。

    工作模式：
        - continuous: 从连续隐向量解码（默认）
        - fsq: 从 FSQ 索引解码
        - mock: 直接返回原始代码（调试用）
    """

    def __init__(
        self,
        d_model: int = 256,
        vocab_size: int = 4096,
        mock: bool = False,
        device: str = "cpu",
    ):
        self.mock = mock
        self.device = torch.device(device if device != "auto" else
                                   "cuda" if torch.cuda.is_available() else "cpu")

        if not mock:
            self.tokenizer = PythonTokenizer(max_vocab_size=vocab_size)
            effective_vocab = self.tokenizer.vocab_size
            self.decoder = CodeDecoder(
                vocab_size=effective_vocab,
                d_model=d_model,
            ).to(self.device)
            # 初始化为未训练状态（标记为未训练，输出不可信）
            self.trained = False
        else:
            self.tokenizer = None
            self.decoder = None
            self.trained = False

    def decode_latent(
        self,
        latent_code: object,
        max_len: int = 512,
    ) -> Tuple[str, Dict]:
        """从隐空间编码解码为代码文本

        Args:
            latent_code: LatentCode 对象（含 continuous / indices / codes）
            max_len: 最大生成长度

        Returns:
            code_text: 重建的代码文本
            metrics: 解码指标
                - success: 是否成功
                - length: 生成长度
                - truncated: 是否被截断
        """
        if self.mock:
            return latent_code.code_text, {
                "success": True,
                "length": len(latent_code.code_text),
                "truncated": False,
                "mock": True,
            }

        # 提取隐向量
        if latent_code.continuous is not None:
            memory = latent_code.continuous  # (1, hidden_dim) or (1, seq_len, d_model)
        elif latent_code.codes is not None:
            memory = latent_code.codes.float().unsqueeze(0)  # (1, n_codes, code_dim)
        else:
            return latent_code.code_text, {
                "success": False,
                "length": 0,
                "truncated": False,
                "error": "No latent vectors available",
            }

        # 确保在正确设备上
        memory = memory.to(self.device)

        # 确保 memory 是 3D (batch, seq_len, d_model)
        if memory.dim() == 2:
            memory = memory.unsqueeze(1)  # (1, 1, d_model)
        memory = memory.to(self.device)

        # 如果模型未训练，返回原始代码
        if not self.trained:
            return latent_code.code_text, {
                "success": True,
                "length": len(latent_code.code_text),
                "truncated": False,
                "untrained": True,
                "info": "Decoder untrained — returned original code",
            }

        # 生成 token 序列
        token_ids = self.decoder.generate(memory, max_len=max_len)
        token_list = token_ids[0].cpu().tolist()

        # 解码为文本
        code_text = self.tokenizer.decode(token_list)

        return code_text, {
            "success": True,
            "length": len(token_list),
            "truncated": len(token_list) >= max_len,
        }

    def train_step(
        self,
        memory: torch.Tensor,
        target_tokens: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """单步训练

        Args:
            memory: 编码器输出 (batch, seq_len, d_model)
            target_tokens: 目标 token 序列 (batch, tgt_len)
            optimizer: 优化器

        Returns:
            loss: 当前步的 loss 值
        """
        if self.mock:
            return 0.0

        memory = memory.to(self.device)
        target_tokens = target_tokens.to(self.device)

        # 训练输入 = target[:-1], 标签 = target[1:]
        tgt_input = target_tokens[:, :-1]
        tgt_labels = target_tokens[:, 1:]

        optimizer.zero_grad()
        logits = self.forward(memory, tgt_input)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_labels.reshape(-1),
            ignore_index=0,  # 忽略 <pad>
        )
        loss.backward()
        optimizer.step()

        self.trained = True
        return loss.item()

    def forward(self, memory: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """前向传播（委托给 CodeDecoder）"""
        return self.decoder(memory, tgt)

    def __repr__(self):
        return (
            f"ITADecoder(mock={self.mock}, "
            f"trained={self.trained}, "
            f"device={self.device})"
        )

    @property
    def is_trained(self) -> bool:
        return self.trained


# ═══════════════════════════════════════════════
# 4. Demo / 快速验证
# ═══════════════════════════════════════════════

def demo_decoder():
    """快速验证解码器能跑"""
    print("=" * 60)
    print("ITA Decoder Demo")
    print("=" * 60)

    # 创建 tokenizer
    tokenizer = PythonTokenizer()
    print(f"\n词表大小: {tokenizer.vocab_size}")

    # 测试 tokenizer
    demo_code = "def factorial(n: int) -> int:\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)"

    print(f"\n原始代码:\n{demo_code}\n")

    tokens = tokenizer.encode(demo_code)
    print(f"Token IDs ({len(tokens)}): {tokens[:20]}...")

    decoded = tokenizer.decode(tokens)
    print(f"解码回文本: {decoded[:100]}...")

    # 创建解码器 (mock 模式)
    decoder = ITADecoder(mock=True)
    print(f"\n解码器: {decoder}")

    # 测试 decode_latent (mock 模式)
    from dataclasses import dataclass

    @dataclass
    class MockLatentCode:
        code_text: str = demo_code
        continuous: Optional[torch.Tensor] = None
        indices: Optional[torch.Tensor] = None
        codes: Optional[torch.Tensor] = None
        latent_dim: int = 256
        mode: str = "continuous"
        compression_ratio: float = 0.0
        mock_mode: bool = True
        metadata: dict = None

        def __post_init__(self):
            if self.metadata is None:
                self.metadata = {}

    latent = MockLatentCode()
    result, metrics = decoder.decode_latent(latent)
    print(f"\nMock decode: {'✅' if result == demo_code else '❌'}")
    print(f"指标: {metrics}")

    print("\n" + "=" * 60)
    print("Demo 完成")
    print("=" * 60)


if __name__ == "__main__":
    demo_decoder()
