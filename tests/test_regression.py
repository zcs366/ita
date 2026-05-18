"""ITA 回归测试框架 — 测试用例

覆盖：
    1. TestCase 验证与指纹
    2. ExecutionEquivalence 三种等价模式
    3. RegressionRunner 注册、运行、增量、快照
    4. HLRegressionBuilder 场景构建
    5. 快照对比与差异检测
"""

import json
import time
from pathlib import Path

import pytest

from src.regression import (
    TestCase,
    TestResult,
    RegressionSnapshot,
    ExecutionEquivalence,
    RegressionRunner,
    HLRegressionBuilder,
)


# ═══════════════════════════════════════════════
# TestCase 基础
# ═══════════════════════════════════════════════

class TestTestCase:
    """TestCase 数据模型验证"""

    def test_valid_case(self):
        case = TestCase(
            name="test.add",
            source="def add(a, b): return a + b",
            inputs=[(1, 2), (0, 0), (-1, 1)],
            expected=[3, 0, 0],
            description="简单加法",
        )
        ok, msg = case.validate()
        assert ok, f"应通过验证: {msg}"

    def test_invalid_syntax(self):
        case = TestCase(
            name="test.bad",
            source="def bad(: : return",
            inputs=[()],
            expected=[None],
        )
        ok, msg = case.validate()
        assert not ok
        assert "语法错误" in msg

    def test_mismatched_io(self):
        case = TestCase(
            name="test.mismatch",
            source="def f(x): return x",
            inputs=[(1,), (2,)],
            expected=[1],  # 2个输入但1个预期
        )
        ok, msg = case.validate()
        assert not ok
        assert "数量不一致" in msg

    def test_checksum_stable(self):
        """相同源码的 checksum 一致"""
        src = "def foo(): return 42"
        c1 = TestCase(name="a", source=src).checksum()
        c2 = TestCase(name="b", source=src).checksum()
        assert c1 == c2

    def test_checksum_changes(self):
        """不同源码的 checksum 不同"""
        c1 = TestCase(name="a", source="def foo(): return 1").checksum()
        c2 = TestCase(name="b", source="def foo(): return 2").checksum()
        assert c1 != c2


# ═══════════════════════════════════════════════
# ExecutionEquivalence
# ═══════════════════════════════════════════════

class TestExecutionEquivalence:
    """执行等价检查器"""

    def test_exact_match(self):
        ok, _ = ExecutionEquivalence.check(42, 42, "exact")
        assert ok

    def test_exact_mismatch(self):
        ok, msg = ExecutionEquivalence.check(42, 43, "exact")
        assert not ok
        assert "43" in msg and "42" in msg

    def test_exact_list(self):
        ok, _ = ExecutionEquivalence.check([1, 2, 3], [1, 2, 3], "exact")
        assert ok

    def test_type_preserved_int(self):
        ok, _ = ExecutionEquivalence.check(42, 42, "type_preserved")
        assert ok

    def test_type_preserved_float_close(self):
        ok, _ = ExecutionEquivalence.check(0.3333333, 0.3333334, "type_preserved")
        assert ok

    def test_type_preserved_float_far(self):
        ok, _ = ExecutionEquivalence.check(0.333, 0.999, "type_preserved")
        assert not ok  # 1e-6 容忍范围

    def test_type_mismatch(self):
        """类型不同 -> 不通过"""
        ok, msg = ExecutionEquivalence.check("42", 42, "type_preserved")
        assert not ok
        assert "类型不匹配" in msg

    def test_exception_match_same(self):
        ok, _ = ExecutionEquivalence.check(
            ValueError("a"), ValueError("b"), "exception_match"
        )
        assert ok

    def test_exception_match_diff(self):
        ok, _ = ExecutionEquivalence.check(
            ValueError("a"), TypeError("a"), "exception_match"
        )
        assert not ok

    def test_none_value(self):
        ok, _ = ExecutionEquivalence.check(None, None)
        assert ok


# ═══════════════════════════════════════════════
# RegressionRunner
# ═══════════════════════════════════════════════

class TestRegressionRunner:
    """回归测试运行器"""

    @pytest.fixture
    def runner(self, tmp_path):
        return RegressionRunner(snapshot_dir=tmp_path)

    def test_register_valid(self, runner):
        case = TestCase(
            name="test.add",
            source="def add(a, b): return a + b",
            inputs=[(1, 2)],
            expected=[3],
        )
        assert runner.register(case) is True
        assert len(runner.cases) == 1

    def test_register_invalid(self, runner):
        case = TestCase(
            name="test.bad",
            source="def bad(: : return",
            inputs=[(1,)],
            expected=[1],
        )
        assert runner.register(case) is False
        assert len(runner.cases) == 0

    def test_register_batch(self, runner):
        base = HLRegressionBuilder.demo_base_cases()
        ok, fail = runner.register_batch(base)
        assert ok == 3  # factorial, quicksort, merge_dicts
        assert fail == 0
        assert len(runner.cases) == 3

    def test_run_all_passes(self, runner):
        """所有 demo base 用例通过"""
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        snapshot = runner.run_all()
        assert snapshot.passed == 3
        assert snapshot.failed == 0
        assert snapshot.total_cases == 3

    def test_run_with_failure(self, runner):
        """失败用例被正确记录"""
        runner.register(TestCase(
            name="test.wrong",
            source="def f(x): return x + 1",
            inputs=[(0,)],
            expected=[42],  # 故意错误
        ))
        snapshot = runner.run_all(fail_fast=False)
        assert snapshot.passed == 0
        assert snapshot.failed == 1
        assert "42" in snapshot.results[0]["failure_reason"]

    def test_run_fail_fast(self, runner):
        """快速失败模式在遇到首个失败时停止"""
        runner.register(TestCase(
            name="test.first",
            source="def f(x): return x",
            inputs=[(0,)],
            expected=[1],  # 失败
        ))
        runner.register(TestCase(
            name="test.second",
            source="def f(x): return x",
            inputs=[(1,)],
            expected=[1],  # 如果跑到这里就通过
        ))
        snapshot = runner.run_all(fail_fast=True)
        assert snapshot.failed == 1
        # second 不应该被执行（因为 fail_fast）
        result_names = [r["name"] for r in snapshot.results]
        assert "test.second" not in result_names

    def test_incremental_no_change(self, runner):
        """增量模式：源码无变化时跳过"""
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        # 第一次全量运行
        runner.run_all()
        # 第二次增量运行（源码未变）
        snapshot = runner.run_all(inc=True)
        assert snapshot.total_cases == 0  # 无变化，跳过

    def test_incremental_with_change(self, runner):
        """增量模式：源码变化时只跑变化的用例"""
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        runner.run_all()  # 第一次全量

        # 修改一个用例的源码
        runner.cases["demo.factorial"].source = (
            "def factorial(n: int) -> int:\n"
            "    if n < 0: raise ValueError\n"
            "    if n <= 1: return 1\n"
            "    return n * factorial(n - 1)"
        )

        snapshot = runner.run_all(inc=True)
        assert snapshot.total_cases == 1  # 只跑 factorial
        assert snapshot.passed == 1
        result_names = [r["name"] for r in snapshot.results]
        assert result_names == ["demo.factorial"]

    def test_snapshot_saved(self, runner):
        """运行后快照被保存到磁盘"""
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        runner.run_all()
        snapshots = list(runner.snapshot_dir.glob("snapshot_*.json"))
        assert len(snapshots) >= 1

    def test_snapshot_loads(self, tmp_path):
        """跨实例加载快照"""
        runner1 = RegressionRunner(snapshot_dir=tmp_path)
        runner1.register_batch(HLRegressionBuilder.demo_base_cases())
        runner1.run_all()

        runner2 = RegressionRunner(snapshot_dir=tmp_path)
        assert len(runner2.snapshots) == 1  # 加载了之前的快照

    def test_compare_to_last_no_change(self, runner):
        """快照对比：无变化"""
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        runner.run_all()
        runner.run_all(inc=True)  # 无变化
        diff = runner.compare_to_last()
        if diff is not None:
            assert len(diff["regressions"]) == 0
            assert len(diff["improvements"]) == 0

    def test_compare_to_last_with_regression(self, runner):
        """快照对比：检测到回归"""
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        runner.run_all()  # 第一次全部通过

        # 故意改坏一个用例
        runner.cases["demo.factorial"].expected = [0, 0, 0, 0]
        runner.run_all()  # 第二次应该失败

        diff = runner.compare_to_last()
        assert diff is not None
        assert "demo.factorial" in diff["regressions"]

    def test_unregister(self, runner):
        runner.register(TestCase(
            name="test.temp",
            source="def f(): return 1",
            inputs=[()],
            expected=[1],
        ))
        assert len(runner.cases) == 1
        runner.unregister("test.temp")
        assert len(runner.cases) == 0

    def test_stats(self, runner):
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        stats = runner.stats()
        assert stats["total"] == 3


# ═══════════════════════════════════════════════
# HLRegressionBuilder
# ═══════════════════════════════════════════════

class TestHLRegressionBuilder:
    """HL场景构建器"""

    def test_base_cases_executable(self, runner_factory):
        runner = runner_factory
        runner.register_batch(HLRegressionBuilder.demo_base_cases())
        snapshot = runner.run_all()
        assert snapshot.passed == 3
        assert snapshot.failed == 0

    def test_edge_cases_executable(self, runner_factory):
        runner = runner_factory
        runner.register_batch(HLRegressionBuilder.demo_edge_cases())
        snapshot = runner.run_all()
        assert snapshot.passed == 3  # identity / lambda / recursion
        assert snapshot.failed == 0

    def test_regression_cases_executable(self, runner_factory):
        runner = runner_factory
        runner.register_batch(HLRegressionBuilder.demo_regression_cases())
        snapshot = runner.run_all()
        assert snapshot.passed == 2  # off_by_one / div_by_zero
        assert snapshot.failed == 0

    def test_benchmark_cases_executable(self, runner_factory):
        runner = runner_factory
        runner.register_batch(HLRegressionBuilder.demo_benchmark_cases())
        snapshot = runner.run_all()
        assert snapshot.passed == 1  # fib
        assert snapshot.failed == 0

    def test_all_cases(self, runner_factory):
        runner = runner_factory
        base = HLRegressionBuilder.demo_base_cases()
        edge = HLRegressionBuilder.demo_edge_cases()
        reg = HLRegressionBuilder.demo_regression_cases()
        bench = HLRegressionBuilder.demo_benchmark_cases()
        runner.register_batch(base + edge + reg + bench)
        snapshot = runner.run_all()
        total = len(base) + len(edge) + len(reg) + len(bench)
        assert snapshot.total_cases == total
        assert snapshot.passed == total
        assert snapshot.failed == 0

    @pytest.fixture
    def runner_factory(self, tmp_path):
        return RegressionRunner(snapshot_dir=tmp_path)


# ═══════════════════════════════════════════════
# 集成测试
# ═══════════════════════════════════════════════

class TestIntegration:
    """端到端回归测试集成"""

    def test_full_regression_lifecycle(self, tmp_path):
        """完整回归测试生命周期：
        注册 → 全量运行 → 快照 → 修改 → 增量运行 → 对比
        """
        runner = RegressionRunner(snapshot_dir=tmp_path)
        runner.register_batch(HLRegressionBuilder.demo_base_cases())

        # 第1轮：全量通过
        s1 = runner.run_all()
        assert s1.passed == 3
        assert s1.failed == 0

        # 修改 factorial：增加负数保护
        runner.cases["demo.factorial"].source = (
            "def factorial(n: int) -> int:\n"
            "    if n < 0:\n"
            "        raise ValueError('negative input')\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)"
        )

        # 第2轮：增量运行
        s2 = runner.run_all(inc=True)
        assert s2.total_cases == 1  # 只改了 factorial
        assert s2.passed == 1

        # 第3轮：增量无变化
        s3 = runner.run_all(inc=True)
        assert s3.total_cases == 0

        # 第4轮：故意引入回归
        runner.cases["demo.quicksort"].source = (
            "def quicksort(arr: list) -> list:\n"
            "    return []  # 故意破坏"
        )
        s4 = runner.run_all(inc=True)
        assert s4.failed == 1

        # 快照对比
        diff = runner.compare_to_last()
        assert diff is not None
        assert len(diff["regressions"]) >= 1

    def test_snapshot_persistence(self, tmp_path):
        """快照持久化：两次运行之间的回归检测"""
        # 第一次会话
        r1 = RegressionRunner(snapshot_dir=tmp_path)
        r1.register_batch(HLRegressionBuilder.demo_base_cases())
        r1.run_all()

        # 模拟第二次会话（新实例）
        r2 = RegressionRunner(snapshot_dir=tmp_path)
        r2.register_batch(HLRegressionBuilder.demo_base_cases())

        # 修改一个用例
        r2.cases["demo.factorial"].expected = [999, 999, 999, 999]

        s2 = r2.run_all()
        assert s2.failed >= 1

        # 与第一次快照对比
        diff = r2.compare_to_last()
        assert diff is not None
        assert "demo.factorial" in diff["regressions"]
