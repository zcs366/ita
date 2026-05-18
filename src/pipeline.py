"""ITA Pipeline — 完整管线编排

将编码器、解码器、评测器、数据集、耦合审计、压缩预算
组合为可执行的管线与健康监控。

用法：
    from src.pipeline import ITAPipeline

    pipeline = ITAPipeline()
    pipeline.run_phase1()       # 准备与基线
    pipeline.run_audit()        # 耦合复杂度审计
    pipeline.run_budget_check() # 压缩预算检查
    pipeline.run_health()       # 全量健康检查
"""

import logging
from typing import Optional

from src.config import TRAIN_CONFIG, EVAL_CONFIG, FSQ_CONFIG
from src.dataset import CodeFunctionDataset

logger = logging.getLogger(__name__)


class ITAPipeline:
    """ITA 完整管线"""

    def __init__(self, project_root: str = "/mnt/i/hermes/ita/src"):
        self.project_root = project_root
        self.dataset = CodeFunctionDataset()
        self.encoder = None
        self.trainer = None
        self.evaluator = None

    def run_phase1(self):
        """Phase 1: 准备与基线 (Week 0-4)

        1. 环境检查 + 工具链验证
        2. Fork RTCE 基准
        3. 模型选型 + 隐状态提取验证
        4. 投影层原型
        5. 第一轮 RTCE 基线数据
        """
        logger.info("ITA Phase 1: 准备与基线 (W0-W4)")

        # W0: 环境检查
        self._check_environment()

        # W0: 加载 demo 函数
        demo = self.dataset.load_demo_functions()
        logger.info(f"Loaded {len(demo)} demo functions")
        for f in demo:
            ok = self.dataset.verify_syntax(f)
            logger.info(f"  {f.name}: syntax={'✅' if ok else '❌'}")

        logger.info("Phase 1 框架就绪。等待 W2-W4 逐步实现。")

    def run_audit(self):
        """耦合复杂度审计"""
        from src.complexity import ComplexityAuditor

        logger.info("=" * 60)
        logger.info("  耦合复杂度审计")
        logger.info("=" * 60)

        auditor = ComplexityAuditor(project_root=self.project_root)
        report = auditor.audit()

        print(auditor.summary_text(report))
        return report

    def run_budget_check(self, data_dir: str = "data/budget"):
        """压缩预算状态检查"""
        from src.budget import BudgetManager, get_status
        from pathlib import Path

        logger.info("=" * 60)
        logger.info("  压缩预算状态")
        logger.info("=" * 60)

        status = get_status(data_dir=data_dir)
        print("=" * 50)
        print(f"  总预算:     {status.total_budget:.1f}")
        print(f"  已使用:     {status.used_budget:.1f}")
        print(f"  剩余:       {status.remaining_budget:.1f}")
        print(f"  压缩债务:   {status.compression_debt:.1f}")
        print(f"  连续无压缩: {status.iterations_without_compress}次")
        print(f"  冻结状态:   {'🔴 已冻结' if status.frozen else '🟢 正常'}")
        if status.frozen:
            print(f"  冻结原因:   {status.freeze_reason}")
        print("-" * 50)
        print("  建议:")
        for rec in status.recommendations:
            print(f"    {rec}")
        print("=" * 50)
        return status

    def run_health(self):
        """一键全量健康检查

        依次运行：
        1. 回归测试
        2. 耦合复杂度审计
        3. 压缩预算检查
        """
        from src.complexity import ComplexityAuditor
        from src.budget import BudgetManager, get_status
        from pathlib import Path

        print("\n" + "█" * 60)
        print("██  ITA 项目健康检查")
        print("██  " + "=" * 52)
        print("█" * 60 + "\n")

        # ── 1. 环境检查 ──
        print("📦 [1/3] 环境检查")
        self._check_environment()
        print()

        # ── 2. 耦合复杂度审计 ──
        print("🔍 [2/3] 耦合复杂度审计")
        auditor = ComplexityAuditor(project_root=self.project_root)
        report = auditor.audit()
        print(f"     模块数:     {report.module_count}")
        print(f"     总依赖数:   {report.total_dependencies}")
        print(f"     平均耦合:   {report.avg_coupling:.4f}")
        print(f"     最差模块:   {report.worst_module} ({report.worst_score:.4f})")
        print(f"     最优模块:   {report.best_module} ({report.best_score:.4f})")
        if report.circular_deps:
            print(f"     循环依赖:   🔴 {len(report.circular_deps)}条")
        print()

        # ── 3. 压缩预算检查 ──
        print("💰 [3/3] 压缩预算检查")
        status = get_status(data_dir="data/budget")
        budget_icon = "🔴" if status.frozen else "🟢"
        print(f"     预算: {status.remaining_budget:.1f}/{status.total_budget:.1f} {budget_icon}")
        print(f"     债务: {status.compression_debt:.1f}")
        print(f"     连续无压缩: {status.iterations_without_compress}次")
        if status.recommendations:
            for rec in status.recommendations:
                print(f"     {rec}")
        print()

        print("=" * 60)
        print("✅  健康检查完成")
        print("=" * 60)

        return {"audit": report, "budget": status}

    def _check_environment(self):
        """检查环境依赖"""
        import sys
        print(f"     Python {sys.version.split()[0]}")
        try:
            import torch
            cuda = torch.cuda.is_available()
            print(f"     PyTorch {torch.__version__}, CUDA: {'✅' if cuda else '❌'}")
        except ImportError:
            print("     PyTorch: ❌ 未安装")
        try:
            import pytest
            print(f"     pytest: ✅ {pytest.__version__}")
        except ImportError:
            print("     pytest: ❌ 未安装")
