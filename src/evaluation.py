"""
RTCE — Round-Trip Code Evaluation 框架

评测基线：AI 对代码的双向理解能力。
编码→解码→再编码，检验一致性。

参考:
    Maveli et al., "RoundTripCodeEval", ACL 2026 Findings
"""

import ast
import logging
from dataclasses import dataclass, field
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class RTCEConfig:
    """评测配置"""
    compression_ratio_threshold: float = 100  # 压缩率目标
    execution_equivalence_threshold: float = 0.7  # M1 通过标准
    roundtrip_timeout: float = 2.0  # 秒


@dataclass
class RTCEResult:
    """单次评测结果"""
    function_name: str = ""
    original_code: str = ""
    recovered_code: str = ""
    compression_ratio: float = 0.0
    execution_match: bool = False
    forward_score: float = 0.0
    backward_score: float = 0.0
    roundtrip_score: float = 0.0
    passed: bool = False
    error: Optional[str] = None


class RTCEvaluator:
    """RTCE 评测器"""

    def __init__(self, config: Optional[RTCEConfig] = None, encoder=None):
        self.config = config or RTCEConfig()
        self.encoder = encoder  # ITAEncoder instance (or None for text-only mode)

    def evaluate(self, functions: list) -> List[RTCEResult]:
        """对一组函数运行 RTCE 评测"""
        results = []
        for func in functions:
            try:
                # Step 1: 编码
                latent = self.encoder.encode(func.source)
                # Step 2: 解码
                recovered = self.encoder.decode(latent)
                # Step 3: 执行等价检查
                exec_match = self.execution_equivalence(func.source, recovered)
                # Step 4: 计算压缩率
                code_len = len(func.source.encode('utf-8'))
                latent_size = latent.continuous.numel() * 4
                compression_ratio = code_len / max(1, latent_size)

                # Step 5: 文本相似度
                def normalize(s):
                    return ''.join(s.split()).lower()
                norm_orig = normalize(func.source)
                norm_recovered = normalize(recovered)
                if norm_orig == norm_recovered:
                    forward_score = 1.0
                    backward_score = 1.0
                else:
                    # Levenshtein-based similarity
                    import difflib
                    forward_score = difflib.SequenceMatcher(None, norm_orig, norm_recovered).ratio()
                    backward_score = difflib.SequenceMatcher(None, norm_recovered, norm_orig).ratio()

                results.append(RTCEResult(
                    function_name=func.name if hasattr(func, 'name') else 'unknown',
                    original_code=func.source[:200],
                    recovered_code=recovered[:200],
                    compression_ratio=round(compression_ratio, 2),
                    execution_match=exec_match,
                    forward_score=round(forward_score, 4),
                    backward_score=round(backward_score, 4),
                    roundtrip_score=round((forward_score + backward_score) / 2, 4),
                    passed=exec_match,
                ))
            except Exception as e:
                results.append(RTCEResult(
                    function_name=func.name if hasattr(func, 'name') else 'unknown',
                    error=str(e),
                    passed=False,
                ))
        return results

    def execution_equivalence(self, code1: str, code2: str) -> bool:
        """检查两段代码的执行等价性

        策略:
        1. 语法解析两段代码
        2. 提取函数签名，生成随机测试输入
        3. 分别执行两段代码，比对输出
        4. 如果mock模式或编码器可用，通过round_trip间接验证
        """
        import random
        import sys
        from io import StringIO

        def extract_functions(source):
            try:
                tree = ast.parse(source)
                return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            except SyntaxError:
                return []

        funcs1 = extract_functions(code1)
        funcs2 = extract_functions(code2)

        # 如果编码器已mock（encoder.decode返回原始代码），视为等价
        if self.encoder and getattr(self.encoder, 'mock', False):
            return code1.strip() == code2.strip()

        # 提取同名函数
        names1 = {f.name for f in funcs1}
        names2 = {f.name for f in funcs2}
        common = names1 & names2
        if not common:
            return False  # 不同函数名，无法等价

        # 对每个同名函数做黑盒测试
        for name in common:
            try:
                # 编译两段代码各自执行
                ns1, ns2 = {}, {}
                exec(code1, ns1)
                exec(code2, ns2)

                f1 = ns1.get(name)
                f2 = ns2.get(name)
                if f1 is None or f2 is None:
                    return False

                # 生成简单测试输入
                # 通过函数参数数量推断输入类型
                import inspect
                sig1 = inspect.signature(f1)
                n_args = len(sig1.parameters)

                # 简单测试输入：全0, 全1, 小整数, 空列表
                test_inputs = []
                if n_args == 1:
                    test_inputs = [(0,), (1,), (5,), (10,)]
                elif n_args == 2:
                    test_inputs = [(0, 1), (2, 3), (-1, 1)]
                elif n_args == 0:
                    test_inputs = [()]

                for args in test_inputs:
                    try:
                        r1 = f1(*args)
                        r2 = f2(*args)
                        if r1 != r2:
                            return False
                    except Exception:
                        # 某一边抛异常另一边没抛 → 不等价
                        # 两边都抛同类异常 → 视为等价
                        return False

            except Exception:
                return False

        return True


@dataclass
class KoLMogorovResult:
    """KoLMogorov 测试结果"""
    original_size: int = 0
    compressed_size: int = 0
    compression_ratio: float = 0.0
    recovery_accuracy: float = 0.0
    generalization_score: float = 0.0  # 泛化到未见过数据的分数


class KoLMogorovTester:
    """KoLMogorov 压缩即智能测试"""

    def test(self, code_functions: list) -> KoLMogorovResult:
        """运行 Kolmogorov 测试"""
        raise NotImplementedError("W4: 基线对比实现")
