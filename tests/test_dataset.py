"""ITA 测试 — 数据集与语法验证"""

import pytest
from src.dataset import CodeFunctionDataset, CodeFunction


class TestCodeFunctionDataset:
    """数据集测试"""

    def setup_method(self):
        self.dataset = CodeFunctionDataset()

    def test_load_demo(self):
        """Demo 函数加载"""
        funcs = self.dataset.load_demo_functions()
        assert len(funcs) == 4, f"Expected 4 demo funcs, got {len(funcs)}"

    def test_syntax_verification_valid(self):
        """有效语法验证"""
        func = CodeFunction(
            name="add",
            source="def add(a, b): return a + b",
        )
        assert self.dataset.verify_syntax(func) is True

    def test_syntax_verification_invalid(self):
        """无效语法拒绝"""
        func = CodeFunction(
            name="bad",
            source="def bad(: : return what",
        )
        assert self.dataset.verify_syntax(func) is False

    def test_demo_all_valid(self):
        """所有 demo 函数语法正确"""
        funcs = self.dataset.load_demo_functions()
        for f in funcs:
            assert self.dataset.verify_syntax(f), f"{f.name} 语法错误"

    def test_factorial_execution(self):
        """验证 factorial demo 可执行"""
        funcs = self.dataset.load_demo_functions()
        fact = [f for f in funcs if f.name == "factorial"][0]
        local_ns = {}
        exec(fact.source, local_ns)
        result = local_ns["factorial"](5)
        assert result == 120, f"factorial(5) expected 120, got {result}"
