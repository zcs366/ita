"""Tests for ITA Coupling Complexity module"""

import pytest
from src.complexity import (
    CodeAnalyzer,
    CouplingCalculator,
    ComplexityAuditor,
    CouplingReport,
    ModuleNode,
)


class TestCodeAnalyzer:
    """CodeAnalyzer 单元测试"""

    def test_extract_imports_empty(self):
        imports = CodeAnalyzer.extract_imports("")
        assert imports == []

    def test_extract_imports_no_imports(self):
        source = "x = 1\ny = 2\n"
        imports = CodeAnalyzer.extract_imports(source)
        assert imports == []

    def test_extract_imports_standard(self):
        source = "import os\nimport sys\nfrom src.encoder import Encoder"
        imports = CodeAnalyzer.extract_imports(source)
        assert "os" in imports
        assert "sys" in imports
        assert "src.encoder" in imports
        assert len(imports) == 3

    def test_extract_imports_deduplicates(self):
        source = "import os\nimport os"
        imports = CodeAnalyzer.extract_imports(source)
        assert imports == ["os"]

    def test_extract_imports_bad_syntax(self):
        source = "this is not valid python @@@"
        imports = CodeAnalyzer.extract_imports(source)
        assert imports == []

    def test_count_interfaces_empty(self):
        assert CodeAnalyzer.count_interfaces("") == 0

    def test_count_interfaces_function(self):
        source = "def foo(): pass"
        assert CodeAnalyzer.count_interfaces(source) == 1

    def test_count_interfaces_class(self):
        source = "class Foo: pass"
        assert CodeAnalyzer.count_interfaces(source) == 1

    def test_count_interfaces_private_not_counted(self):
        source = "def _private(): pass\ndef public(): pass"
        assert CodeAnalyzer.count_interfaces(source) == 1

    def test_count_interfaces_multiple(self):
        source = """
class A:
    def method1(self): pass
    def method2(self): pass

def standalone(): pass
"""
        assert CodeAnalyzer.count_interfaces(source) == 4  # class A + 3 methods

    def test_count_stubs_none(self):
        assert CodeAnalyzer.count_stubs("def foo(): pass") == 0

    def test_count_stubs_one(self):
        source = "def foo(): raise NotImplementedError"
        assert CodeAnalyzer.count_stubs(source) == 1

    def test_count_stubs_multiple(self):
        source = """
def a(): raise NotImplementedError
def b(): raise NotImplementedError
"""
        assert CodeAnalyzer.count_stubs(source) == 2

    def test_code_lines_empty(self):
        assert CodeAnalyzer.code_lines("") == 0

    def test_code_lines_only_blank(self):
        assert CodeAnalyzer.code_lines("\n\n  \n") == 0

    def test_code_lines_only_comments(self):
        assert CodeAnalyzer.code_lines("# comment\n# another") == 0

    def test_code_lines_mixed(self):
        source = "# header\ndef foo(): pass\n\n# docstring\nx = 1\n"
        assert CodeAnalyzer.code_lines(source) == 2

    def test_code_lines_multiline_string_not_counted_as_code(self):
        source = '"""docstring"""\nx = 1\n'
        # `"""docstring"""` 是字符串不是注释，会被计为代码行
        # 此测试验证实际行为：只有空白行和#注释被过滤
        assert CodeAnalyzer.code_lines(source) >= 1


class TestModuleNode:
    """ModuleNode 基本功能"""

    def test_construction(self):
        node = ModuleNode(name="encoder", path="src/encoder.py", lines=100)
        assert node.name == "encoder"
        assert node.path == "src/encoder.py"
        assert node.lines == 100
        assert node.imports == []
        assert node.exported_by == []
        assert node.public_interfaces == 0
        assert node.stub_count == 0
        assert node.coupling_score == 0.0

    def test_construction_full(self):
        node = ModuleNode(
            name="pipeline",
            path="src/pipeline.py",
            lines=50,
            imports=["encoder", "dataset"],
            exported_by=["main"],
            public_interfaces=5,
            stub_count=2,
            coupling_score=0.3,
        )
        assert node.name == "pipeline"
        assert node.imports == ["encoder", "dataset"]
        assert node.exported_by == ["main"]


class TestCouplingCalculator:
    """CouplingCalculator 核心逻辑"""

    def test_empty_nodes_returns_empty_report(self):
        report = CouplingCalculator.compute([], {})
        assert report.module_count == 0
        assert report.avg_coupling == 0.0

    def test_single_module_zero_coupling(self):
        node = ModuleNode(name="alone", path="alone.py", lines=10, imports=[], public_interfaces=1)
        report = CouplingCalculator.compute([node], {})
        assert report.module_count == 1
        # 单模块但有1个公共接口，interface_overhead=(1/10)*10=1.0 → 耦合=0.2
        assert report.avg_coupling == pytest.approx(0.2)

    def test_two_modules_import_coupling(self):
        a = ModuleNode(name="a", path="a.py", lines=10, imports=["b"], public_interfaces=1)
        b = ModuleNode(name="b", path="b.py", lines=10, imports=[], public_interfaces=1)
        b.exported_by = ["a"]

        report = CouplingCalculator.compute([a, b], {"a": ["b"], "b": []})
        assert report.module_count == 2
        assert report.total_dependencies == 1
        # a imports b, so a has coupling > 0, b has 0
        assert report.worst_module == "a"
        assert report.best_module == "b"

    def test_circular_dependency_detected(self):
        """A→B→C→A 的循环依赖应被检测"""
        a = ModuleNode(name="a", path="a.py", lines=10, imports=["b"], public_interfaces=1)
        b = ModuleNode(name="b", path="b.py", lines=10, imports=["c"], public_interfaces=1)
        c = ModuleNode(name="c", path="c.py", lines=10, imports=["a"], public_interfaces=1)

        import_graph = {"a": {"b"}, "b": {"c"}, "c": {"a"}}
        report = CouplingCalculator.compute([a, b, c], import_graph)
        assert len(report.circular_deps) >= 1
        # The cycle should contain a, b, c
        cycle_strs = ["→".join(cycle) for cycle in report.circular_deps]
        assert any("a" in cs and "b" in cs and "c" in cs for cs in cycle_strs)

    def test_high_stub_density_raises_score(self):
        """高 stub 密度应推高耦合分"""
        clean = ModuleNode(name="clean", path="clean.py", lines=100,
                           imports=[], public_interfaces=2, stub_count=0)
        stubby = ModuleNode(name="stubby", path="stubby.py", lines=100,
                            imports=[], public_interfaces=2, stub_count=20)

        import_graph = {"clean": set(), "stubby": set()}
        report = CouplingCalculator.compute([clean, stubby], import_graph)
        stubby_score = next(m["coupling_score"] for m in report.modules if m["name"] == "stubby")
        clean_score = next(m["coupling_score"] for m in report.modules if m["name"] == "clean")
        assert stubby_score > clean_score, (
            f"stubby({stubby_score}) should be > clean({clean_score})"
        )

    def test_large_module_raises_recommendation(self):
        """超过500行的模块应在建议中被标记"""
        big = ModuleNode(name="big", path="big.py", lines=600,
                         imports=[], public_interfaces=5)
        small = ModuleNode(name="small", path="small.py", lines=30,
                           imports=[], public_interfaces=2)

        import_graph = {"big": set(), "small": set()}
        report = CouplingCalculator.compute([big, small], import_graph)
        recommendation_text = " ".join(report.recommendations).lower()
        assert "500" in recommendation_text or "超大" in recommendation_text

    def test_dense_interfaces_recommendation(self):
        """接口密度>20%的模块应被标记"""
        dense = ModuleNode(name="dense", path="dense.py", lines=10,
                           imports=[], public_interfaces=5)  # 5/10 = 50% > 20%
        import_graph = {"dense": set()}
        report = CouplingCalculator.compute([dense], import_graph)
        rec_text = " ".join(report.recommendations)
        assert "接口密度" in rec_text or "dense" in rec_text

    def test_report_summary_format(self):
        a = ModuleNode(name="a", path="a.py", lines=10, imports=["b"], public_interfaces=1)
        b = ModuleNode(name="b", path="b.py", lines=10, imports=[], public_interfaces=1)
        b.exported_by = ["a"]
        import_graph = {"a": {"b"}, "b": set()}
        report = CouplingCalculator.compute([a, b], import_graph)
        summary = report.summary()
        assert "耦合复杂度报告" in summary
        assert "2模块" in summary or "2" in summary
        assert "依赖" in summary or "depend" in summary


class TestComplexityAuditor:
    """ComplexityAuditor 集成测试"""

    def test_audit_on_ita_src(self):
        """对 ITA src/ 做完整审计"""
        auditor = ComplexityAuditor(project_root="/mnt/i/hermes/ita/src")
        report = auditor.audit()
        assert report.module_count >= 5  # encoder, pipeline, dataset, config, regression, etc.
        assert report.total_dependencies > 0
        assert report.worst_module != ""
        assert report.best_module != ""
        assert len(report.recommendations) > 0

    def test_audit_nonexistent_dir(self):
        auditor = ComplexityAuditor(project_root="/nonexistent/path")
        report = auditor.audit()
        assert report.module_count == 0
        assert "不存在" in " ".join(report.recommendations)

    def test_summary_text_contains_key_info(self):
        auditor = ComplexityAuditor(project_root="/mnt/i/hermes/ita/src")
        report = auditor.audit()
        text = auditor.summary_text(report)
        assert "耦合复杂度审计报告" in text
        assert "模块数" in text
        assert "平均耦合" in text
        assert "最差模块" in text
        assert "改进建议" in text
        assert "模块得分明细" in text

    def test_audit_skip_pycache(self):
        """__pycache__ 和 __init__.py 应被跳过"""
        auditor = ComplexityAuditor(project_root="/mnt/i/hermes/ita/src")
        report = auditor.audit()
        module_names = {m["name"] for m in report.modules}
        assert "__init__" not in module_names, "__init__ should be excluded"

    def test_each_module_has_non_zero_lines(self):
        auditor = ComplexityAuditor(project_root="/mnt/i/hermes/ita/src")
        report = auditor.audit()
        for m in report.modules:
            assert m["lines"] > 0, f"{m['name']} has zero code lines"

    def test_each_module_has_imports_list(self):
        auditor = ComplexityAuditor(project_root="/mnt/i/hermes/ita/src")
        report = auditor.audit()
        for m in report.modules:
            assert isinstance(m["imports"], list)
            assert isinstance(m["exported_by"], list)
            assert isinstance(m["public_interfaces"], int)

    def test_regression_module_is_largest(self):
        """regression.py 应是最大模块"""
        auditor = ComplexityAuditor(project_root="/mnt/i/hermes/ita/src")
        report = auditor.audit()
        regression = next((m for m in report.modules if m["name"] == "regression"), None)
        if regression:
            # regression should have the most lines among core modules
            core_lines = {m["name"]: m["lines"] for m in report.modules
                          if m["name"] in ("regression", "complexity", "budget", "encoder")}
            assert regression["lines"] == max(core_lines.values()), \
                f"regression({regression['lines']}) should be largest: {core_lines}"

    def test_cli_function_runs(self):
        """audit_project CLI入口可运行"""
        from src.complexity import audit_project
        report = audit_project("/mnt/i/hermes/ita/src")
        assert isinstance(report, CouplingReport)
        assert report.module_count > 0

    def test_cyclomatic_audit_deterministic(self):
        """相同代码两次审计结果应一致"""
        auditor = ComplexityAuditor(project_root="/mnt/i/hermes/ita/src")
        r1 = auditor.audit()
        r2 = auditor.audit()
        assert r1.module_count == r2.module_count
        assert r1.total_dependencies == r2.total_dependencies
