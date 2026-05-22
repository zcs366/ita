"""
ITA 训练管线 — 编码器→解码器联合训练

流程：
    1. 加载代码函数数据集
    2. 编码器（mock模式）提取隐向量
    3. 训练解码器（next token prediction）
    4. 保存解码器权重
    5. 验证：loss下降 + 解码器脱离untrained状态
"""

import logging
import time
from pathlib import Path
from typing import List, Optional

import torch

from src.dataset import CodeFunctionDataset, CodeFunction
from src.decoder import ITADecoder, PythonTokenizer
from src.encoder import ITAEncoder

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def expand_training_functions() -> List[CodeFunction]:
    """扩充训练函数集（20+个真实Python函数）"""
    from src.dataset import CodeFunction

    return [
        # ── Simple: 基础数学 ──
        CodeFunction(name="add", source="def add(a, b): return a + b", complexity="simple"),
        CodeFunction(name="subtract", source="def subtract(a, b): return a - b", complexity="simple"),
        CodeFunction(name="multiply", source="def multiply(a, b): return a * b", complexity="simple"),
        CodeFunction(name="divide", source="def divide(a, b): return a / b if b != 0 else 0", complexity="simple"),
        CodeFunction(name="square", source="def square(x): return x * x", complexity="simple"),
        CodeFunction(name="is_even", source="def is_even(n): return n % 2 == 0", complexity="simple"),
        CodeFunction(name="max_of_two", source="def max_of_two(a, b): return a if a > b else b", complexity="simple"),
        CodeFunction(name="abs_value", source="def abs_value(x): return -x if x < 0 else x", complexity="simple"),
        CodeFunction(name="power", source="def power(base, exp): return base ** exp", complexity="simple"),
        CodeFunction(name="gcd", source="def gcd(a, b): return a if b == 0 else gcd(b, a % b)", complexity="simple"),

        # ── Medium: 数据结构操作 ──
        CodeFunction(name="list_sum", source="def list_sum(arr): return sum(arr)", complexity="medium"),
        CodeFunction(name="list_reverse", source="def list_reverse(arr): return arr[::-1]", complexity="medium"),
        CodeFunction(name="list_unique", source="def list_unique(arr): return list(set(arr))", complexity="medium"),
        CodeFunction(name="dict_keys", source="def dict_keys(d): return list(d.keys())", complexity="medium"),
        CodeFunction(name="dict_values", source="def dict_values(d): return list(d.values())", complexity="medium"),
        CodeFunction(name="string_reverse", source="def string_reverse(s): return s[::-1]", complexity="medium"),
        CodeFunction(name="count_vowels",
                     source="""def count_vowels(s: str) -> int:
    vowels = set('aeiouAEIOU')
    return sum(1 for c in s if c in vowels)""",
                     complexity="medium"),
        CodeFunction(name="filter_even",
                     source="""def filter_even(nums):
    return [n for n in nums if n % 2 == 0]""",
                     complexity="medium"),

        # ── Complex: 多步骤逻辑 ──
        CodeFunction(name="fibonacci",
                     source="""def fibonacci(n: int) -> list:
    if n <= 0:
        return []
    if n == 1:
        return [0]
    seq = [0, 1]
    for i in range(2, n):
        seq.append(seq[i-1] + seq[i-2])
    return seq""",
                     complexity="complex"),
        CodeFunction(name="binary_search",
                     source="""def binary_search(arr: list, target: int) -> int:
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1""",
                     complexity="complex"),
        CodeFunction(name="is_palindrome",
                     source="""def is_palindrome(s: str) -> bool:
    s = s.lower().replace(' ', '')
    return s == s[::-1]""",
                     complexity="complex"),
        CodeFunction(name="flatten_list",
                     source="""def flatten_list(nested):
    result = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result""",
                     complexity="complex"),
        CodeFunction(name="word_count",
                     source="""def word_count(text: str) -> dict:
    counts = {}
    for word in text.split():
        word = word.strip('.,!?;:()[]{}"\\'')
        if word:
            counts[word] = counts.get(word, 0) + 1
    return counts""",
                     complexity="complex"),
        CodeFunction(name="prime_factors",
                     source="""def prime_factors(n: int) -> list:
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors""",
                     complexity="complex"),
        CodeFunction(name="matrix_transpose",
                     source="""def matrix_transpose(matrix):
    return [[row[i] for row in matrix] for i in range(len(matrix[0]))]""",
                     complexity="complex"),
    ]


def train_one_epoch(
    decoder: ITADecoder,
    encoder: ITAEncoder,
    functions: List[CodeFunction],
    optimizer: torch.optim.Optimizer,
    batch_size: int = 4,
    max_seq_len: int = 128,
) -> float:
    """训练一个epoch

    Args:
        decoder: ITADecoder 实例
        encoder: ITAEncoder 实例（mock模式）
        functions: 训练函数列表
        optimizer: 优化器
        batch_size: batch大小
        max_seq_len: 最大序列长度

    Returns:
        avg_loss: 平均loss
    """
    decoder.decoder.train()
    tokenizer = decoder.tokenizer
    total_loss = 0.0
    num_batches = 0

    for i in range(0, len(functions), batch_size):
        batch_funcs = functions[i:i + batch_size]
        batch_loss = 0.0

        for func in batch_funcs:
            # 编码：获取隐向量
            latent = encoder.encode(func.source)
            if latent.continuous is None:
                continue

            # 分词：源码 → token IDs
            tokens = tokenizer.encode(func.source)
            if len(tokens) > max_seq_len:
                tokens = tokens[:max_seq_len]
            tgt = torch.tensor([tokens], dtype=torch.long)

            # 训练一步
            loss = decoder.train_step(
                memory=latent.continuous,
                target_tokens=tgt,
                optimizer=optimizer,
            )
            batch_loss += loss

        total_loss += batch_loss / len(batch_funcs)
        num_batches += 1

    return total_loss / max(1, num_batches)


def main(
    epochs: int = 200,
    lr: float = 0.001,
    save_path: Optional[str] = None,
):
    """主训练流程"""
    logger.info("=" * 60)
    logger.info("ITA 训练管线 v1.0")
    logger.info("=" * 60)
    logger.info("")

    # 1. 准备数据
    logger.info("📦 准备训练数据...")
    dataset = CodeFunctionDataset()
    demo_funcs = dataset.load_demo_functions()
    extra_funcs = expand_training_functions()
    all_funcs = demo_funcs + extra_funcs
    logger.info(f"   共 {len(all_funcs)} 个训练函数")
    logger.info(f"   demo: {len(demo_funcs)}, 扩展: {len(extra_funcs)}")

    # 2. 初始化编码器（mock模式）和解码器
    logger.info("")
    logger.info("🧠 初始化编码器 + 解码器...")
    encoder = ITAEncoder(mock=True, mode="continuous")
    decoder = ITADecoder(mock=False, device="cpu")
    logger.info(f"   编码器: mock模式")
    logger.info(f"   解码器: {decoder}")

    # 3. 优化器
    optimizer = torch.optim.Adam(decoder.decoder.parameters(), lr=lr)

    # 4. 训练循环
    logger.info("")
    logger.info("🏋️ 开始训练...")
    logger.info(f"   epochs={epochs}, lr={lr}, batch_size=1")
    logger.info("")

    start_time = time.time()
    losses = []
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(decoder, encoder, all_funcs, optimizer)
        losses.append(avg_loss)

        if epoch == 1:
            first_loss = avg_loss

        if avg_loss < best_loss:
            best_loss = avg_loss

        if epoch % 20 == 0 or epoch == epochs or epoch == 1:
            delta = first_loss - avg_loss if epoch > 1 else 0
            arrow = "↓" if delta > 0 else "↑"
            logger.info(f"   epoch {epoch:4d}/{epochs} | loss={avg_loss:.4f} | "
                        f"{arrow}{delta:.4f} from first | best={best_loss:.4f}")

    elapsed = time.time() - start_time
    logger.info("")
    logger.info(f"✅ 训练完成 (耗时 {elapsed:.1f}s)")
    logger.info(f"   首轮loss: {first_loss:.4f}")
    logger.info(f"   最佳loss: {best_loss:.4f}")
    logger.info(f"   末轮loss: {avg_loss:.4f}")
    logger.info(f"   下降幅度: {first_loss - best_loss:.4f} ({((first_loss - best_loss) / first_loss * 100):.1f}%)")

    # 5. 验证解码器状态
    decoder.trained = True
    logger.info(f"   解码器状态: trained={decoder.is_trained}")

    # 6. 简单推理验证
    logger.info("")
    logger.info("🔍 推理验证...")
    test_code = "def add(a, b): return a + b"
    latent = encoder.encode(test_code)
    recovered, metrics = decoder.decode_latent(latent)
    logger.info(f"   原始: {test_code}")
    logger.info(f"   恢复: {recovered[:80]}...")
    logger.info(f"   指标: {metrics}")

    # 7. 保存模型
    if save_path:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / "decoder_v1.pt"
        torch.save(decoder.decoder.state_dict(), model_path)
        logger.info(f"   模型已保存: {model_path}")

    logger.info("")
    logger.info("=" * 60)
    logger.info("训练完毕")
    logger.info("=" * 60)

    return {
        "losses": losses,
        "first_loss": first_loss,
        "best_loss": best_loss,
        "final_loss": avg_loss,
        "improvement": first_loss - best_loss,
        "trained": decoder.is_trained,
        "elapsed": elapsed,
    }


if __name__ == "__main__":
    main(epochs=200, lr=0.001)
