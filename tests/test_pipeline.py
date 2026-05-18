"""ITA 测试 — 管道运行"""

import pytest
from src.pipeline import ITAPipeline


class TestPipeline:
    """管道初始化和 Phase 1"""

    def test_pipeline_init(self):
        """管道初始化"""
        pipeline = ITAPipeline()
        assert pipeline is not None

    def test_pipeline_env_check(self):
        """环境检查不抛异常"""
        pipeline = ITAPipeline()
        pipeline._check_environment()  # 只要不抛就行

    def test_pipeline_phase1(self, caplog):
        """Phase 1 运行"""
        import logging
        caplog.set_level(logging.INFO)
        pipeline = ITAPipeline()
        pipeline.run_phase1()
        assert any("ITA Phase 1" in msg for msg in caplog.messages)

    def test_pipeline_audit_returns_report(self):
        """耦合审计返回 CouplingReport"""
        pipeline = ITAPipeline()
        report = pipeline.run_audit()
        from src.complexity import CouplingReport
        assert isinstance(report, CouplingReport)
        assert report.module_count > 0
        assert report.worst_module != ""

    def test_pipeline_budget_check(self):
        """压缩预算检查返回 BudgetStatus"""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = ITAPipeline()
            # 使用临时目录防止干扰现有数据
            status = pipeline.run_budget_check(data_dir=tmp)
            from src.budget import BudgetStatus
            assert isinstance(status, BudgetStatus)
            assert status.total_budget == 10.0

    def test_pipeline_health_returns_dict(self):
        """全量健康检查返回字典"""
        pipeline = ITAPipeline()
        result = pipeline.run_health()
        assert isinstance(result, dict)
        assert "audit" in result
        assert "budget" in result
        assert result["audit"].module_count > 0

    def test_pipeline_project_root_configurable(self):
        """可以指定项目目录"""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = ITAPipeline(project_root=tmp)
            report = pipeline.run_audit()
            assert report.module_count == 0  # 临时目录没有 .py 文件

    def test_health_cli_importable(self):
        """health.py 可导入"""
        import importlib.util
        spec = importlib.util.spec_from_file_location("health", "health.py")
        assert spec is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "run_health")
        assert hasattr(mod, "run_audit")
        assert hasattr(mod, "run_budget")
