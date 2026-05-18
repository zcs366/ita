"""
ITA Coupling Complexity — 耦合复杂度度量模块

HEURISTIC LEARNING 核心概念：
    耦合复杂度 = 编码Agent一次更新需要兼顾的相互关联的
    状态、规则、测试、反馈和历史约束的总数量。

    关键规则：
    - 不取决于代码行数。500行好代码 < 80行坏代码
    - 模块边界越清晰，耦合复杂度越可控
    - 反馈信号越清晰，Agent能处理的耦合复杂度越高
    - 压缩防止退化（"只增长不压缩，必成屎山"）

本模块度量ITA项目的五个耦合维度：
    1. MODULE_COUPLING — 模块间依赖数
    2. INTERFACE_STABILITY — 公共接口变更频率
    3. TEST_COVERAGE — 测试覆盖率
    4. OBSERVABILITY — 系统可观测性
    5. ROLLBACK_COST — 回滚成本
"""

import ast
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════

@dataclass
class ModuleNode:
    """单个模块的耦合信息"""
    name: str                     # 模块名（如 "encoder"）
    path: str                     # 文件路径
    lines: int                    # 代码行数
    imports: List[str] = field(default_factory=list)    # 导入的模块
    exported_by: List[str] = field(default_factory=list) # 被哪些模块导入
    public_interfaces: int = 0   # 公共接口数量（类+函数数量）
    stub_count: int = 0          # NotImplementedError 数量（未完成度）
    coupling_score: float = 0.0  # 耦合得分（0=完美, 1=极差）


@dataclass
class CouplingReport:
    """完整耦合评估报告"""
    timestamp: str
    module_count: int
    modules: List[dict]          # 序列化的 ModuleNode
    total_dependencies: int
    avg_coupling: float
    worst_module: str
    worst_score: float
    best_module: str
    best_score: float
    circular_deps: List[List[str]]  # 循环依赖链
    recommendations: List[str]

    def summary(self) -> str:
        return (f"耦合复杂度报告 [{self.timestamp}]: "
                f"{self.module_count}模块, "
                f"{self.total_dependencies}依赖, "
                f"平均耦合={self.avg_coupling:.2f}, "
                f"最差={self.worst_module}({self.worst_score:.2f})")


# ═══════════════════════════════════════════════
# 代码分析器
# ═══════════════════════════════════════════════

class CodeAnalyzer:
    """Python源码静态分析：提取模块结构、依赖、接口"""

    @staticmethod
    def extract_imports(source: str) -> List[str]:
        """从源码中提取所有导入的本地模块名"""
        imports = []
        try:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module and node.module.startswith("src"):
                        imports.append(node.module)
                    # 相对导入
                    elif node.level > 0 and node.module:
                        imports.append(f"relative.{node.module}")
        except SyntaxError:
            pass
        return sorted(set(imports))

    @staticmethod
    def count_interfaces(source: str) -> int:
        """计算公共接口数（类定义+函数定义）"""
        count = 0
        try:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not node.name.startswith("_"):
                        count += 1
                elif isinstance(node, ast.ClassDef):
                    count += 1
        except SyntaxError:
            pass
        return count

    @staticmethod
    def count_stubs(source: str) -> int:
        """统计 NotImplementedError 数量（未完成的标记）"""
        return source.count("NotImplementedError")

    @staticmethod
    def code_lines(source: str) -> int:
        """统计有效代码行数（不含空行和注释）"""
        lines = 0
        for line in source.split("\n"):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                lines += 1
        return lines


# ═══════════════════════════════════════════════
# 耦合计算器
# ═══════════════════════════════════════════════

class CouplingCalculator:
    """耦合复杂度计算器

    五维耦合评分（每维0-1，1=最差）：
        1. Import Coupling (0.3权重): 模块导入数 / 模块总数
        2. Interface Overhead (0.2权重): 接口数 / 代码行数（归一化）
        3. Stub Density (0.2权重): stub数 / 代码行数（未完成度）
        4. Fan-in/Fan-out (0.2权重): 被引用+引用其他模块 / 2倍模块数
        5. Module Size (0.1权重): 行数偏离中位数的程度
    """

    WEIGHTS = {
        "import_coupling": 0.30,
        "interface_overhead": 0.20,
        "stub_density": 0.20,
        "fan_in_out": 0.20,
        "size_deviation": 0.10,
    }

    @staticmethod
    def compute(nodes: List[ModuleNode],
                import_map: Dict[str, List[str]]) -> CouplingReport:
        """计算整项目的耦合复杂度"""
        n = len(nodes)
        if n == 0:
            return CouplingReport(
                timestamp=datetime.now().isoformat(),
                module_count=0, modules=[], total_dependencies=0,
                avg_coupling=0.0, worst_module="", worst_score=0.0,
                best_module="", best_score=0.0,
                circular_deps=[], recommendations=[],
            )

        # 构建导入映射（谁导入了谁）
        import_graph = {}  # node_name → set(imported_node_names)
        all_node_names = {nd.name for nd in nodes}
        for nd in nodes:
            local_imports = set()
            for imp in nd.imports:
                # 匹配 src.xxx → xxx
                for part in imp.split("."):
                    if part in all_node_names:
                        local_imports.add(part)
            import_graph[nd.name] = local_imports

        # 计算全量依赖数
        total_deps = sum(len(deps) for deps in import_graph.values())

        # 计算每模块耦合得分
        line_counts = [nd.lines for nd in nodes]
        median_lines = sorted(line_counts)[len(line_counts) // 2] if line_counts else 0
        max_lines = max(line_counts) if line_counts else 1

        scores = {}
        for nd in nodes:
            # 1) Import Coupling: 导入数 / 模块数
            import_count = len(import_graph.get(nd.name, set()))
            ic = min(1.0, import_count / max(1, n - 1))

            # 2) Interface Overhead: 接口数/行数，归一化
            ifo = min(1.0, (nd.public_interfaces / max(1, nd.lines)) * 10)

            # 3) Stub Density: stub数/行数，归一化
            sd = min(1.0, (nd.stub_count / max(1, nd.lines)) * 5)

            # 4) Fan-in/Fan-out
            fan_in = len(nd.exported_by)
            fan_out = len(import_graph.get(nd.name, set()))
            fifo = min(1.0, (fan_in + fan_out) / max(1, 2 * (n - 1)))

            # 5) Size Deviation
            sdev = min(1.0, abs(nd.lines - median_lines) / max(1, max_lines - median_lines))

            score = (CouplingCalculator.WEIGHTS["import_coupling"] * ic +
                     CouplingCalculator.WEIGHTS["interface_overhead"] * ifo +
                     CouplingCalculator.WEIGHTS["stub_density"] * sd +
                     CouplingCalculator.WEIGHTS["fan_in_out"] * fifo +
                     CouplingCalculator.WEIGHTS["size_deviation"] * sdev)

            nd.coupling_score = round(score, 4)
            scores[nd.name] = score

        # 检测循环依赖
        circular = CouplingCalculator._find_cycles(nodes, import_graph)

        avg = sum(scores.values()) / n if n > 0 else 0
        worst = max(scores, key=scores.get) if scores else ""
        best = min(scores, key=scores.get) if scores else ""

        # 生成建议
        recs = CouplingCalculator._recommendations(
            scores, nodes, circular, import_graph, total_deps)

        return CouplingReport(
            timestamp=datetime.now().isoformat(),
            module_count=n,
            modules=[asdict(nd) for nd in nodes],
            total_dependencies=total_deps,
            avg_coupling=round(avg, 4),
            worst_module=worst,
            worst_score=round(scores.get(worst, 0), 4),
            best_module=best,
            best_score=round(scores.get(best, 0), 4),
            circular_deps=circular,
            recommendations=recs,
        )

    @staticmethod
    def _find_cycles(nodes: List[ModuleNode],
                     graph: Dict[str, Set[str]]) -> List[List[str]]:
        """检测循环依赖（DFS）"""
        cycles = []
        visited = set()
        path = []

        def dfs(node, depth=0):
            if depth > 20:  # 防止过深
                return
            if node in path:
                cycle_start = path.index(node)
                cycle = path[cycle_start:] + [node]
                cycles.append(cycle)
                return
            if node in visited:
                return
            visited.add(node)
            path.append(node)
            for neighbor in graph.get(node, set()):
                dfs(neighbor, depth + 1)
            path.pop()

        for node in graph:
            dfs(node)

        return cycles

    @staticmethod
    def _recommendations(scores: Dict[str, float],
                         nodes: List[ModuleNode],
                         circular: List[List[str]],
                         graph: Dict[str, Set[str]],
                         total_deps: int) -> List[str]:
        """生成改进建议"""
        recs = []
        n = len(nodes)

        # 高耦合模块警告
        threshold = 0.4
        high = [(name, score) for name, score in scores.items()
                if score > threshold]
        high.sort(key=lambda x: -x[1])
        if high:
            worst_three = high[:3]
            recs.append(
                f"🔴 {len(high)}模块耦合度>0.4: "
                + ", ".join(f"{n}({s:.2f})" for n, s in worst_three)
                + ("..." if len(high) > 3 else ""))

        # 循环依赖警告
        if circular:
            recs.append(f"🔴 检测到{len(circular)}条循环依赖链，需重构: "
                        + "; ".join("→".join(c) for c in circular[:3]))

        # 高stub密度（未完成度）
        stubby = [(nd.name, nd.stub_count, nd.lines)
                  for nd in nodes if nd.stub_count > 0]
        if stubby:
            stubby.sort(key=lambda x: -x[1] / max(1, x[2]))
            top_stub = stubby[:3]
            recs.append(
                f"⚠️ 未完成模块(NotImplementedError): "
                + ", ".join(f"{n}({s}stubs/{l}lines)"
                           for n, s, l in top_stub))

        # 模块大小异常
        big = [nd for nd in nodes if nd.lines > 500]
        if big:
            recs.append(f"⚠️ 超大模块(>{500}行): "
                        + ", ".join(f"{nd.name}({nd.lines}行)" for nd in big))

        # 接口过密
        dense = [(nd.name, nd.public_interfaces, nd.lines)
                 for nd in nodes
                 if nd.lines > 0 and nd.public_interfaces / nd.lines > 0.2]
        if dense:
            dense.sort(key=lambda x: -x[1] / x[2])
            recs.append(f"⚠️ 接口密度过高(>20%行数): "
                        + ", ".join(f"{n}({i}接口/{l}行)"
                                   for n, i, l in dense[:3]))

        if not recs:
            recs.append("✅ 耦合复杂度在可接受范围内")

        return recs


# ═══════════════════════════════════════════════
# 审计器
# ═══════════════════════════════════════════════

class ComplexityAuditor:
    """核战队耦合复杂度审计器

    用法：
        auditor = ComplexityAuditor(project_root="ita/src")
        report = auditor.audit()
        print(report.summary())
    """

    def __init__(self, project_root: str = "src"):
        self.project_root = Path(project_root)
        self.analyzer = CodeAnalyzer()
        self.calculator = CouplingCalculator()

    def audit(self) -> CouplingReport:
        """对项目进行完整的耦合复杂度审计"""
        if not self.project_root.exists():
            logger.warning(f"项目目录不存在: {self.project_root}")
            return CouplingReport(
                timestamp=datetime.now().isoformat(),
                module_count=0, modules=[], total_dependencies=0,
                avg_coupling=0.0, worst_module="", worst_score=0.0,
                best_module="", best_score=0.0,
                circular_deps=[], recommendations=["项目目录不存在"],
            )

        nodes: List[ModuleNode] = []
        import_map: Dict[str, List[str]] = {}

        # 扫描所有 .py 文件
        py_files = sorted(self.project_root.rglob("*.py"))
        for f in py_files:
            # 跳过 __init__ 和 __pycache__
            if f.name == "__init__.py" or "__pycache__" in str(f):
                continue
            try:
                source = f.read_text(encoding="utf-8")
            except Exception:
                continue

            rel_path = f.relative_to(self.project_root.parent)
            module_name = f.stem

            imports = self.analyzer.extract_imports(source)
            interfaces = self.analyzer.count_interfaces(source)
            stubs = self.analyzer.count_stubs(source)
            lines = self.analyzer.code_lines(source)

            node = ModuleNode(
                name=module_name,
                path=str(rel_path),
                lines=lines,
                imports=imports,
                public_interfaces=interfaces,
                stub_count=stubs,
            )
            nodes.append(node)
            import_map[module_name] = imports

        # 建立被引用关系
        all_names = {nd.name for nd in nodes}
        for nd in nodes:
            for imp in nd.imports:
                for part in imp.split("."):
                    if part in all_names and part != nd.name:
                        # 找到被引用的模块
                        for ref_node in nodes:
                            if ref_node.name == part:
                                if nd.name not in ref_node.exported_by:
                                    ref_node.exported_by.append(nd.name)

        report = self.calculator.compute(nodes, import_map)
        return report

    def summary_text(self, report: CouplingReport) -> str:
        """生成可读的审计摘要"""
        lines = [
            "=" * 60,
            "  耦合复杂度审计报告",
            "=" * 60,
            f"  时间: {report.timestamp}",
            f"  模块数: {report.module_count}",
            f"  总依赖数: {report.total_dependencies}",
            f"  平均耦合: {report.avg_coupling:.4f} (0=完美, 1=极差)",
            f"  最差模块: {report.worst_module} ({report.worst_score:.4f})",
            f"  最优模块: {report.best_module} ({report.best_score:.4f})",
            "-" * 60,
        ]

        if report.circular_deps:
            lines.append(f"  循环依赖: {len(report.circular_deps)}条")
            for c in report.circular_deps[:5]:
                lines.append(f"    {' → '.join(c)}")
            lines.append("-" * 60)

        lines.append("  改进建议:")
        for rec in report.recommendations:
            lines.append(f"    {rec}")

        # 模块详细得分
        lines.append("-" * 60)
        lines.append("  模块得分明细:")
        modules_sorted = sorted(report.modules,
                                key=lambda m: m["coupling_score"],
                                reverse=True)
        for m in modules_sorted:
            lines.append(
                f"    {m['name']:20s} "
                f"耦合={m['coupling_score']:.4f} "
                f"行数={m['lines']:>4d} "
                f"接口={m['public_interfaces']:>2d} "
                f"stub={m['stub_count']:>2d} "
                f"导入={len(m['imports']):>2d} "
                f"被引={len(m['exported_by']):>2d}")

        lines.append("=" * 60)
        return "\n".join(lines)


# ═══════════════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════════════

def audit_project(project_root: str = "src") -> CouplingReport:
    """便捷入口：审计项目并返回报告"""
    auditor = ComplexityAuditor(project_root)
    return auditor.audit()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    report = audit_project()
    auditor = ComplexityAuditor()
    print(auditor.summary_text(report))
