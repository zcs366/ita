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
