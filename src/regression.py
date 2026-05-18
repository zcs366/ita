"""
ITA Regression Framework — HL风格回归测试系统

HEURISTIC LEARNING 核心原则：
    1. 回归测试性（Regression-testability）：旧能力固化在测试中，不依赖权重存储
    2. 吸收反馈（Absorb feedback）：失败案例写回系统
    3. 压缩历史（Compress history）：零散补丁整合为简洁架构

本框架在ITA项目中的角色：
    - 每次编码器/解码器改动后自动验证核心函数集的双向一致性
    - 维护历史回归测试快照（snapshot），可回溯每次改动的效果
    - 吸收失败案例，防止同一问题反复出现

设计参考：
    - Learning Beyond Gradients (Jiayi Weng, OpenAI 2026): Heuristic System 的回归测试机制
    - 核心概念：执行等价（execution equivalence）而非token精确匹配
"""

import ast
import hashlib
import json
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 数据模型
# ──────────────────────────────────────────────

@dataclass
class TestCase:
    """单个回归测试用例

    一个用例 = 一个函数源码 + 一组输入/预期输出对
    """
    name: str
    source: str                    # 函数源码
    inputs: List[Tuple] = field(default_factory=list)       # 输入参数列表（元组）
    expected: List[object] = field(default_factory=list)    # 预期输出列表
    description: str = ""
    category: str = "unit"         # unit | edge | regression | benchmark

    def validate(self) -> Tuple[bool, str]:
        """验证用例本身的有效性：
        - 语法正确
        - inputs 和 expected 长度一致
        """
        try:
            ast.parse(self.source)
        except SyntaxError as e:
            return False, f"语法错误: {e}"

        if len(self.inputs) != len(self.expected):
            return False, (f"inputs({len(self.inputs)}) 与 "
                           f"expected({len(self.expected)}) 数量不一致")

        return True, "ok"

    def checksum(self) -> str:
        """源码的 SHA256 指纹，用于快速检测代码变化"""
        return hashlib.sha256(self.source.encode()).hexdigest()[:16]


@dataclass
class TestResult:
    """单用例测试结果"""
    name: str
    passed: bool
    run_time_ms: float
    failure_reason: str = ""
    actual_output: object = None
    expected_output: object = None
    checksum_before: str = ""
    checksum_after: str = ""


@dataclass
class RegressionSnapshot:
    """回归快照 — 编码器改动前后的回归测试结果"""
    snapshot_id: str               # 唯一标识（时间戳+hash）
    timestamp: str                 # ISO 格式时间
    description: str               # 改动描述
    total_cases: int = 0
    passed: int = 0
    failed: int = 0
    fail_rate: float = 0.0
    results: List[dict] = field(default_factory=list)  # 序列化后的结果

    def summary(self) -> str:
        """一行摘要"""
        total = self.total_cases
        return (f"[{self.snapshot_id}] {self.description}: "
                f"{self.passed}/{total} passed "
                f"({self.fail_rate:.1%} failed)")


# ──────────────────────────────────────────────
# 核心回归引擎
# ──────────────────────────────────────────────

class ExecutionEquivalence:
    """执行等价检查器

    HL的核心洞察：代码策略的"正确性"不是通过token精确匹配来判断，
    而是通过执行等价（输入→输出的映射关系一致）来判断。

    支持的等价模式：
        1. exact_match — 输出精确匹配
        2. type_preserved — 类型一致+值在容忍范围内（浮点）
        3. exception_match — 异常类型一致
    """

    @staticmethod
    def check(actual: object, expected: object,
              mode: str = "exact") -> Tuple[bool, str]:
        """检查实际输出与预期输出是否等价"""
        if mode == "exact":
            return ExecutionEquivalence._exact(actual, expected)
        elif mode == "type_preserved":
            return ExecutionEquivalence._type_preserved(actual, expected)
        elif mode == "exception_match":
            return ExecutionEquivalence._exception_match(actual, expected)
        else:
            return ExecutionEquivalence._exact(actual, expected)

    @staticmethod
    def _exact(actual, expected) -> Tuple[bool, str]:
        if actual == expected:
            return True, "ok"
        return False, f"期望 {expected!r}, 实际 {actual!r}"

    @staticmethod
    def _type_preserved(actual, expected) -> Tuple[bool, str]:
        if type(actual) != type(expected):
            return False, f"类型不匹配: {type(actual)} vs {type(expected)}"
        if isinstance(actual, float):
            if abs(actual - expected) < 1e-6:
                return True, "ok"
            return False, f"浮点偏差: {actual} vs {expected}"
        return ExecutionEquivalence._exact(actual, expected)

    @staticmethod
    def _exception_match(actual, expected) -> Tuple[bool, str]:
        """异常类型匹配（都抛了同一类异常算等价）"""
        if type(actual) == type(expected):
            return True, "ok"
        return False, f"异常类型不匹配: {type(actual)} vs {type(expected)}"


class RegressionRunner:
    """回归测试运行器 — 一个"测试即文档"的系统

    每次运行自动：
        1. 加载所有注册的测试用例
        2. 逐个执行并比对预期输出
        3. 记录回归快照
        4. 检查与上次快照的差异

    特性：
        - 增量模式（inc=True）：只运行source有变化/新增的用例
        - 全量模式（inc=False）：运行所有注册用例
        - 快速失败（fail_fast）：遇到第一个失败就停止（开发时）
        - 完整验证（fail_fast=False：跑完全部的失败再报告
    """

    def __init__(self, snapshot_dir: Optional[Path] = None):
        self.cases: Dict[str, TestCase] = {}       # name → TestCase
        self.snapshots: List[RegressionSnapshot] = []
        self._checksums: Dict[str, str] = {}        # 累积 checksum 地图
        self.snapshot_dir = snapshot_dir or Path("data/regression_snapshots")
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._load_snapshots()

    # ── 用例管理 ──

    def register(self, case: TestCase) -> bool:
        """注册一个测试用例"""
        ok, msg = case.validate()
        if not ok:
            logger.warning(f"注册失败 [{case.name}]: {msg}")
            return False
        self.cases[case.name] = case
        logger.info(f"注册用例 [{case.name}]: {case.description}")
        return True

    def register_batch(self, cases: List[TestCase]) -> Tuple[int, int]:
        """批量注册，返回 (成功数, 失败数)"""
        ok, fail = 0, 0
        for c in cases:
            if self.register(c):
                ok += 1
            else:
                fail += 1
        return ok, fail

    def unregister(self, name: str) -> bool:
        """注销用例"""
        if name in self.cases:
            del self.cases[name]
            return True
        return False

    def get_changed_cases(self, reference: Dict[str, str]) -> List[str]:
        """获取源码有变化的用例名列表

        与 reference 中的 checksum 对比，不一致或新增即为"已变化"
        """
        changed = []
        for name, case in self.cases.items():
            current = case.checksum()
            if name not in reference or reference[name] != current:
                changed.append(name)
        return changed

    def stats(self) -> dict:
        """当前注册用例统计"""
        categories = {}
        for case in self.cases.values():
            # 从用例名提取类别（如 "demo.factorial" → "demo"）
            cat = case.name.split(".")[0] if "." in case.name else "other"
            categories[cat] = categories.get(cat, 0) + 1
        return {
            "total": len(self.cases),
            "categories": categories,
        }

    # ── 执行 ──

    def run_all(self, fail_fast: bool = False,
                inc: bool = False,
                mode: str = "exact") -> RegressionSnapshot:
        """运行所有/增量回归测试

        Args:
            fail_fast: 遇到第一个失败即停止
            inc: 增量模式（只跑源码有变化的用例）
            mode: 等价模式（exact | type_preserved | exception_match）

        Returns:
            RegressionSnapshot: 测试快照
        """
        snapshot_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + hex(id(self))[-6:]
        results = []

        # 增量模式：筛选源码变化的用例
        to_run: Dict[str, TestCase] = {}
        if inc:
            last_snapshot = self._last_checksums()
            changed = self.get_changed_cases(last_snapshot)
            to_run = {n: c for n, c in self.cases.items() if n in changed}
            if not to_run:
                logger.info("增量模式：无变化，跳过")
                return RegressionSnapshot(
                    snapshot_id=snapshot_id,
                    timestamp=datetime.now().isoformat(),
                    description="增量运行（无变化，跳过）",
                    total_cases=0, passed=0, failed=0,
                )
            logger.info(f"增量模式：{len(to_run)}/{len(self.cases)} 用例有变化")
        else:
            to_run = dict(self.cases)

        passed = 0
        failed = 0

        for name, case in to_run.items():
            t0 = time.perf_counter()
            checksum_before = case.checksum()

            try:
                # 编译并执行函数
                local_ns = {}
                exec(case.source, local_ns)

                # 函数名解析：四层回退
                # 1) name 的末段（demo.factorial → factorial）
                # 2) name 本身
                # 3) exec 后命名空间中所有 callable
                # 4) AST 中搜索所有 FunctionDef
                func = None
                name_last = name.split(".")[-1]
                if name_last in local_ns and callable(local_ns[name_last]):
                    func = local_ns[name_last]
                elif name in local_ns and callable(local_ns[name]):
                    func = local_ns[name]
                else:
                    # 遍历所有 callable
                    callables = {k: v for k, v in local_ns.items()
                                 if callable(v) and not k.startswith("_")}
                    if len(callables) == 1:
                        func = list(callables.values())[0]
                    elif len(callables) > 1:
                        # AST 找 FunctionDef 的 name
                        try:
                            tree = ast.parse(case.source)
                            func_defs = [n.name for n in ast.walk(tree)
                                         if isinstance(n, ast.FunctionDef)]
                            if func_defs:
                                func = local_ns.get(func_defs[0])
                        except SyntaxError:
                            pass

                if func is None:
                    raise ValueError(f"函数 {name} 未在源码中定义")

                # 逐输入测试
                case_ok = True
                case_failure = ""
                actual_output = None

                for i, (inputs, expected) in enumerate(zip(case.inputs,
                                                           case.expected)):
                    actual = func(*inputs) if isinstance(inputs, tuple) else func(inputs)
                    eq, reason = ExecutionEquivalence.check(actual, expected, mode)

                    if not eq:
                        case_ok = False
                        case_failure = f"case #{i}: {reason}"
                        actual_output = actual
                        if fail_fast:
                            break

                elapsed = (time.perf_counter() - t0) * 1000

                if case_ok:
                    passed += 1
                    results.append(asdict(TestResult(
                        name=name, passed=True,
                        run_time_ms=round(elapsed, 2),
                        checksum_before=checksum_before,
                    )))
                else:
                    failed += 1
                    results.append(asdict(TestResult(
                        name=name, passed=False,
                        run_time_ms=round(elapsed, 2),
                        failure_reason=case_failure,
                        actual_output=str(actual_output),
                        expected_output=str(case.expected),
                        checksum_before=checksum_before,
                    )))
                    if fail_fast:
                        break

            except Exception as e:
                elapsed = (time.perf_counter() - t0) * 1000
                failed += 1
                results.append(asdict(TestResult(
                    name=name, passed=False,
                    run_time_ms=round(elapsed, 2),
                    failure_reason=f"执行异常: {e}\n{traceback.format_exc()}",
                    checksum_before=checksum_before,
                )))
                if fail_fast:
                    break

        total = passed + failed
        snapshot = RegressionSnapshot(
            snapshot_id=snapshot_id,
            timestamp=datetime.now().isoformat(),
            description=(f"{'增量' if inc else '全量'}回归测试 "
                         f"({mode}模式)"),
            total_cases=total,
            passed=passed,
            failed=failed,
            fail_rate=failed / total if total > 0 else 0.0,
            results=results,
        )

        self.snapshots.append(snapshot)
        self._save_snapshot(snapshot)

        # 更新累积 checksum
        for r in results:
            if r.get("checksum_before"):
                self._checksums[r["name"]] = r["checksum_before"]
        self._log_summary(snapshot)

        return snapshot

    def compare_to_last(self) -> Optional[dict]:
        """与上次非空快照对比，返回增量差异

        Returns:
            {
                "regressions": [...],   # 上次通过这次失败的（回归）
                "improvements": [...],  # 上次失败这次通过的
                "new": [...],           # 新增的用例
                "removed": [...],       # 删除的用例
            }
        """
        # 找最近一个有最多结果的快照作为基准
        current = self.snapshots[-1] if self.snapshots else None
        previous = max((s for s in self.snapshots[:-1] if s.total_cases > 0),
                       key=lambda s: s.total_cases, default=None)

        if current is None or previous is None:
            return None

        prev_pass = {r["name"] for r in previous.results if r["passed"]}
        prev_fail = {r["name"] for r in previous.results if not r["passed"]}
        curr_pass = {r["name"] for r in current.results if r["passed"]}
        curr_fail = {r["name"] for r in current.results if not r["passed"]}

        return {
            "regressions": list(prev_pass & curr_fail),
            "improvements": list(prev_fail & curr_pass),
            "new": list(curr_pass | curr_fail - prev_pass - prev_fail),
            "removed": list(prev_pass | prev_fail - curr_pass - curr_fail),
        }

    # ── 快照管理 ──

    def _save_snapshot(self, snapshot: RegressionSnapshot):
        """保存快照到磁盘"""
        path = self.snapshot_dir / f"snapshot_{snapshot.snapshot_id}.json"
        with open(path, "w") as f:
            json.dump(asdict(snapshot), f, indent=2, default=str)

    def _load_snapshots(self):
        """加载已有快照并重建累积 checksum 地图"""
        for f in sorted(self.snapshot_dir.glob("snapshot_*.json")):
            try:
                with open(f) as fh:
                    data = json.load(fh)
                snapshot = RegressionSnapshot(**data)
                self.snapshots.append(snapshot)
                # 加载时重建 checksum 地图（最新优先）
                for r in snapshot.results:
                    if r.get("checksum_before"):
                        # 不存在才写入（已存在说明更新的快照已有）
                        if r["name"] not in self._checksums:
                            self._checksums[r["name"]] = r["checksum_before"]
            except (json.JSONDecodeError, KeyError):
                logger.warning(f"快照文件损坏: {f}")

    def _last_checksums(self) -> Dict[str, str]:
        """获取累积 checksum 地图"""
        return dict(self._checksums)

    def _log_summary(self, snapshot: RegressionSnapshot):
        """打印摘要"""
        logger.info("=" * 60)
        logger.info(snapshot.summary())
        if snapshot.failed > 0:
            for r in snapshot.results:
                if not r["passed"]:
                    logger.warning(f"  ❌ {r['name']}: {r['failure_reason']}")
        logger.info("=" * 60)


# ──────────────────────────────────────────────
# HL专用回归场景构建器
# ──────────────────────────────────────────────

class HLRegressionBuilder:
    """构建HL风格回归测试用例

    HL风格的典型回归场景：
        1. 基线用例（base） — 核心函数集的基础功能
        2. 边界用例（edge） — 边界条件
        3. 回归用例（regression） — 历史上曾失败过的场景
        4. 压力用例（benchmark） — 性能退化检测
    """

    @staticmethod
    def demo_base_cases() -> List[TestCase]:
        """构建ITA Demo函数的回归测试用例"""
        return [
            TestCase(
                name="demo.factorial",
                source="""def factorial(n: int) -> int:
    if n <= 1:
        return 1
    return n * factorial(n - 1)""",
                inputs=[(0,), (1,), (5,), (10,)],
                expected=[1, 1, 120, 3628800],
                description="阶乘 — 基础递归函数",
                category="unit",
            ),
            TestCase(
                name="demo.quicksort",
                source="""def quicksort(arr: list) -> list:
    if len(arr) <= 1:
        return arr
    pivot = arr[0]
    left = [x for x in arr[1:] if x <= pivot]
    right = [x for x in arr[1:] if x > pivot]
    return quicksort(left) + [pivot] + quicksort(right)""",
                inputs=[([],), ([1],), ([3, 1, 2],),
                        ([5, 3, 8, 1, 9, 2],)],
                expected=[[],
                          [1],
                          [1, 2, 3],
                          [1, 2, 3, 5, 8, 9]],
                description="快排 — 分治排序算法",
                category="unit",
            ),
            TestCase(
                name="demo.merge_dicts",
                source="""from typing import Dict, Any

def merge_dicts(d1: Dict[str, Any], d2: Dict[str, Any]) -> Dict[str, Any]:
    result = d1.copy()
    for k, v in d2.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_dicts(result[k], v)
        else:
            result[k] = v
    return result""",
                inputs=[
                    ({"a": 1}, {"b": 2}),
                    ({"a": {"x": 1}}, {"a": {"y": 2}}),
                    ({"a": 1, "b": 2}, {"b": 3, "c": 4}),
                ],
                expected=[
                    {"a": 1, "b": 2},
                    {"a": {"x": 1, "y": 2}},
                    {"a": 1, "b": 3, "c": 4},
                ],
                description="合并字典 — 递归深度合并",
                category="unit",
            ),
        ]

    @staticmethod
    def demo_edge_cases() -> List[TestCase]:
        """边界条件用例 — HL实验中会遇到的各种退化场景"""
        return [
            TestCase(
                name="edge.empty",
                source="def identity(x): return x",
                inputs=[(None,), ("",), (0,), ([],), ({},)],
                expected=[None, "", 0, [], {}],
                description="恒等函数 — 不同空值类型",
                category="edge",
            ),
            TestCase(
                name="edge.single_line",
                source="add = lambda a, b: a + b",
                inputs=[(1, 2), (-1, 1), (0, 0)],
                expected=[3, 0, 0],
                description="lambda — 但M1编码器需正确处理lambda",
                category="edge",
            ),
            TestCase(
                name="edge.recursion_depth",
                source="""def recurse(n):
    if n <= 0:
        return 0
    return 1 + recurse(n - 1)""",
                inputs=[(0,), (1,), (100,)],
                expected=[0, 1, 100],
                description="递归 — 深度递归测试（100层）",
                category="edge",
            ),
        ]

    @staticmethod
    def demo_regression_cases() -> List[TestCase]:
        """历史回归用例 — 模拟HL实验中曾修复过的问题

        HL论文提到：编码Agent一次有效代码更新就修复了问题。
        回归测试确保同一个问题不会再次出现。
        """
        return [
            TestCase(
                name="regression.off_by_one",
                source="""def range_sum(n: int) -> int:
    \"\"\"0 到 n 的整数和\"\"\"
    if n <= 0:
        return 0
    return n * (n + 1) // 2""",
                inputs=[(0,), (1,), (5,), (100,)],
                expected=[0, 1, 15, 5050],
                description="范围求和 — 曾因 off-by-one 返回错误值",
                category="regression",
            ),
            TestCase(
                name="regression.div_by_zero",
                source="""def safe_divide(a: float, b: float) -> float:
    if b == 0:
        return float('inf')
    return a / b""",
                inputs=[(1, 2), (5, 0), (0, 5), (-3, 2)],
                expected=[0.5, float('inf'), 0.0, -1.5],
                description="安全除法 — 曾因除零问题被修复",
                category="regression",
            ),
        ]

    @staticmethod
    def demo_benchmark_cases() -> List[TestCase]:
        """性能退化检测用例"""
        return [
            TestCase(
                name="benchmark.fib_recursive",
                source="""def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)""",
                inputs=[(0,), (1,), (10,)],
                expected=[0, 1, 55],
                description="斐波那契 — 基准函数（注意性能退化）",
                category="benchmark",
            ),
        ]
